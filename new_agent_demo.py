import argparse, json, os, re, sys, time
from dataclasses import dataclass
from typing import List, Dict, Any, Iterable, Tuple
from collections import Counter

from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# Optional: students can expand/modify this
STOP = {
    "the", "and", "for", "that", "with", "this", "from", "into", "than", "your", "you",
    "are", "was", "were", "have", "has", "had", "use", "used", "using", "about", "how",
    "can", "will", "more", "less", "very", "over", "under", "their", "there", "then",
    "our", "out", "on", "in", "of", "to", "by", "a", "an", "is", "it", "as",
}


# -------------------------
# Text cleanup + extraction
# -------------------------

def strip_code_and_md(s: str) -> str:
    """
    Remove markdown/code artifacts from model output.
    - remove fenced code blocks
    - remove inline backticks
    - normalize whitespace
    """
    s = str(s)
    # Remove code fences (```json ... ``` or ``` ... ```)
    s = re.sub(r'```[a-z]*\n', '', s)
    s = re.sub(r'```', '', s)
    # Remove inline backticks
    s = re.sub(r'`([^`]+)`', r'\1', s)
    # Normalize whitespace
    s = " ".join(s.split())
    return s


def extract_json_block(text: str) -> str:
    """
    Extract the first JSON object from a text response.
    If none is present, wrap text like: {"message": "<cleaned text>"}.
    """
    text = str(text).strip()
    
    # Try to find JSON object in the text
    # Look for outermost braces
    start = text.find('{')
    if start == -1:
        # No JSON found, wrap the cleaned text
        cleaned = strip_code_and_md(text)
        return json.dumps({"message": cleaned})
    
    # Find matching closing brace
    brace_count = 0
    end = start
    for i in range(start, len(text)):
        if text[i] == '{':
            brace_count += 1
        elif text[i] == '}':
            brace_count -= 1
            if brace_count == 0:
                end = i + 1
                break
    
    if brace_count == 0:
        return text[start:end]
    else:
        # Malformed JSON, wrap it
        cleaned = strip_code_and_md(text)
        return json.dumps({"message": cleaned})


def tokens(txt: str) -> List[str]:
    """
    Tokenize into lowercase words (keep hyphens), filter junk.
    """
    # Extract words (alphanumeric with optional hyphens)
    words = re.findall(r"[a-z][a-z\-]+", str(txt).lower())
    # Filter out very short words (less than 2 chars)
    words = [w for w in words if len(w) >= 2]
    return words


def ngrams(words: List[str], n: int) -> Iterable[Tuple[str, ...]]:
    """
    Yield word n-grams from a token list.
    """
    for i in range(max(0, len(words) - n + 1)):
        yield tuple(words[i:i + n])


def phrase_candidates(title: str, content: str, maxn: int = 12) -> List[str]:
    """
    Build tag candidates derived ONLY from title+content.
    Approach:
      - tokenize + remove STOP words
      - gather bigrams/trigrams
      - rank by frequency
      - fall back to unigrams
      - return up to maxn
    """
    # Combine title and content
    text = f"{title} {content}"
    
    # Tokenize
    words = tokens(text)
    
    # Remove stop words
    filtered_words = [w for w in words if w not in STOP]
    
    if not filtered_words:
        return []
    
    candidates = []
    
    # Collect trigrams (3-word phrases)
    trigram_list = [" ".join(ng) for ng in ngrams(filtered_words, 3)]
    trigram_counts = Counter(trigram_list)
    
    # Collect bigrams (2-word phrases)
    bigram_list = [" ".join(ng) for ng in ngrams(filtered_words, 2)]
    bigram_counts = Counter(bigram_list)
    
    # Collect unigrams
    unigram_counts = Counter(filtered_words)
    
    # Add top trigrams
    for phrase, count in trigram_counts.most_common(4):
        if len(candidates) >= maxn:
            break
        candidates.append(phrase)
    
    # Add top bigrams
    for phrase, count in bigram_counts.most_common(6):
        if len(candidates) >= maxn:
            break
        if phrase not in candidates:
            candidates.append(phrase)
    
    # Add top unigrams as fallback
    for word, count in unigram_counts.most_common(8):
        if len(candidates) >= maxn:
            break
        if word not in candidates:
            candidates.append(word)
    
    return candidates[:maxn]


def generate_fallback_summary(title: str, content: str, max_words: int = 25) -> str:
    """
    Generate a simple extractive summary from the content.
    Takes the first sentence or first max_words from content.
    """
    # Try to get first sentence
    sentences = re.split(r'[.!?]+', content.strip())
    if sentences and sentences[0]:
        first_sentence = sentences[0].strip()
        words = first_sentence.split()
        if len(words) <= max_words:
            summary = first_sentence
            if not summary.endswith('.'):
                summary += '.'
            return summary
        else:
            # Truncate to max_words
            summary = ' '.join(words[:max_words])
            if not summary.endswith('.'):
                summary += '.'
            return summary
    
    # Fallback: just take first max_words from content
    words = content.strip().split()
    summary = ' '.join(words[:max_words])
    if not summary.endswith('.'):
        summary += '.'
    return summary


# -------------------------
# Output schema coercion
# -------------------------

def coerce_reply(raw_obj: Any, title: str, content: str, strict: bool) -> Dict[str, Any]:
    """
    Coerce arbitrary model output into the required schema:
      {
        "thought": str,
        "message": str (non-empty, <= 60 words),
        "data": {
          "tags": [str, str, str],        # exactly 3 topical tags
          "summary": str,                # <= 25 words, ends with '.'
          "issues": [str, ...],
          "changes_made": str            # optional, for reviewer feedback
        }
      }

    strict=True: enforce at least two multi-word tags
    """
    result = {
        "thought": "",
        "message": "",
        "data": {
            "tags": [],
            "summary": "",
            "issues": [],
            "changes_made": ""
        }
    }
    
    # Extract thought
    if isinstance(raw_obj, dict):
        result["thought"] = str(raw_obj.get("thought", "")).strip()
        
        # Extract message
        msg = str(raw_obj.get("message", "")).strip()
        if msg:
            # Limit to 60 words
            words = msg.split()
            if len(words) > 60:
                msg = " ".join(words[:60])
            result["message"] = msg
        else:
            result["message"] = "Processing complete."
        
        # Extract data section
        data = raw_obj.get("data", {})
        if isinstance(data, dict):
            # Extract tags
            tags = data.get("tags", [])
            if isinstance(tags, list):
                # Clean and limit to 3 tags
                cleaned_tags = [str(t).strip() for t in tags if str(t).strip()]
                result["data"]["tags"] = cleaned_tags[:3]
            
            # Ensure exactly 3 tags
            candidates = phrase_candidates(title, content, maxn=12)
            while len(result["data"]["tags"]) < 3:
                if candidates:
                    result["data"]["tags"].append(candidates.pop(0))
                else:
                    result["data"]["tags"].append(f"topic {len(result['data']['tags']) + 1}")
            
            # Extract summary
            summary = str(data.get("summary", "")).strip()
            # List of placeholder/invalid summaries to detect
            invalid_summaries = [
                "Summary not available.",
                "Summary not available",
                "Your summary here.",
                "Your summary here",
                "summary here",
                "brief summary",
                "summary",
                ""
            ]
            
            # Check if summary is valid (not a placeholder and has substance)
            is_valid = (
                summary and 
                summary.lower() not in [s.lower() for s in invalid_summaries] and
                len(summary.split()) > 3  # Must have more than 3 words to be real
            )
            
            if is_valid:
                # Remove ellipses
                summary = summary.replace("...", "").replace("…", "")
                # Limit to 25 words
                words = summary.split()
                if len(words) > 25:
                    summary = " ".join(words[:25])
                # Ensure ends with period
                if summary and not summary.endswith('.'):
                    summary += '.'
                result["data"]["summary"] = summary
            else:
                # Generate fallback summary
                result["data"]["summary"] = generate_fallback_summary(title, content, max_words=25)
            
            # Extract issues
            issues = data.get("issues", [])
            if isinstance(issues, list):
                result["data"]["issues"] = [str(i).strip() for i in issues if str(i).strip()]
            
            # Extract changes_made (for Reviewer feedback)
            changes_made = str(data.get("changes_made", "")).strip()
            if changes_made:
                result["data"]["changes_made"] = changes_made
    else:
        # Raw object is not a dict, use default values
        result["message"] = "Processing complete."
        candidates = phrase_candidates(title, content, maxn=12)
        result["data"]["tags"] = candidates[:3] if len(candidates) >= 3 else ["topic 1", "topic 2", "topic 3"]
        result["data"]["summary"] = generate_fallback_summary(title, content, max_words=25)
    
    # Strict mode: enforce at least two multi-word tags
    if strict:
        multi_word_count = sum(1 for tag in result["data"]["tags"] if len(tag.split()) > 1)
        if multi_word_count < 2:
            candidates = phrase_candidates(title, content, maxn=12)
            multi_word_candidates = [c for c in candidates if len(c.split()) > 1]
            
            # Replace single-word tags with multi-word ones
            new_tags = []
            for tag in result["data"]["tags"]:
                if len(tag.split()) > 1:
                    new_tags.append(tag)
                elif multi_word_candidates:
                    new_tags.append(multi_word_candidates.pop(0))
                else:
                    new_tags.append(tag)
            
            result["data"]["tags"] = new_tags[:3]
    
    return result


def parse_and_coerce(text: str, title: str, content: str, strict: bool) -> Dict[str, Any]:
    """
    - extract_json_block()
    - json.loads()
    - coerce_reply()
    - handle JSON parse failures gracefully
    """
    try:
        json_str = extract_json_block(text)
        obj = json.loads(json_str)
    except Exception as e:
        # JSON parse failed, create object from cleaned text
        cleaned = strip_code_and_md(text)
        obj = {"message": cleaned}
    
    return coerce_reply(obj, title, content, strict)


# -------------------------
# Agent wrapper
# -------------------------

@dataclass
class SimpleAgent:
    name: str
    system: str
    model: Any  # LangChain ChatModel

    def respond(
        self,
        conversation: List[Dict[str, str]],
        task: str,
        title: str,
        content: str,
        strict: bool,
    ) -> Dict[str, Any]:
        """
        - Build a ChatPromptTemplate with system + human instructions
        - Inject task + conversation history
        - Run chain: prompt | model | StrOutputParser()
        - parse_and_coerce() the output into the required schema
        """
        # Enhanced prompt with clearer instructions
        if self.name == "Planner":
            human_msg = (
                "Blog Title: {title}\n"
                "Blog Content: {content}\n\n"
                "Create exactly 3 topical tags that describe this blog post. "
                "Prefer multi-word phrases over single words. "
                "Also write a one-sentence summary (maximum 25 words) that captures the main idea.\n\n"
                "Return JSON with this structure:\n"
                "{{\n"
                '  "thought": "your analysis",\n'
                '  "message": "brief explanation",\n'
                '  "data": {{\n'
                '    "tags": ["tag1", "tag2", "tag3"],\n'
                '    "summary": "Your summary here.",\n'
                '    "issues": []\n'
                '  }}\n'
                "}}"
            )
            prompt = ChatPromptTemplate.from_messages([
                ("system", self.system),
                ("human", human_msg),
            ])
            raw = (prompt | self.model | StrOutputParser()).invoke({
                "title": title,
                "content": content[:500]  # Limit content length for small model
            })
        else:
            prompt = ChatPromptTemplate.from_messages([
                ("system", self.system),
                ("human",
                 "Task:\n{task}\n\nConversation so far:\n{history}\n\n"
                 "Return ONLY one JSON object (no code fences, no markdown, no explanations). "
                 "Keys: thought (string), message (non-empty, <=60 words, no code), "
                 "data.tags (array of exactly 3 topical tags), "
                 "data.summary (<=25 words, no ellipses), data.issues (array), "
                 "data.changes_made (string describing any changes you made, or 'none' if no changes).\n"
                 "Do not add extra text outside JSON."
                ),
            ])
            history_text = "\n".join([f'{m["role"]}: {m["content"]}' for m in conversation]) or "(empty)"
            raw = (prompt | self.model | StrOutputParser()).invoke({
                "task": task,
                "history": history_text
            })

        return parse_and_coerce(raw, title, content, strict)


# -------------------------
# CLI entrypoint
# -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", default="Your Blog Title Here")
    ap.add_argument("--content", default="Your blog post content goes here.")
    ap.add_argument("--email", default="student@example.com")
    ap.add_argument("--model", default=os.environ.get("SMOL_MODEL", "smollm:1.7b"))
    ap.add_argument("--base_url", default=os.environ.get("OLLAMA_URL", "http://localhost:11434"))
    ap.add_argument("--turns", type=int, default=1)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    # Initialize Ollama chat model
    try:
        llm = ChatOllama(
            model=args.model,
            temperature=0.0,
            base_url=args.base_url,
            num_ctx=2048,
            format="json",  # asks Ollama to produce JSON when supported
        )
    except Exception:
        print(
            "Failed to initialize ChatOllama. Is Ollama running and the model available?\n"
            "Try: `ollama serve` and `ollama pull smollm:1.7b`.",
            file=sys.stderr,
        )
        raise

    # Define three agents (Planner -> Reviewer -> Finalizer)
    planner = SimpleAgent(
        name="Planner",
        system=(
            "You are a helpful assistant that analyzes blog posts and creates topical tags and summaries. "
            "Analyze the blog title and content carefully. Create exactly 3 topical tags that capture "
            "the main themes (prefer multi-word phrases). Write a concise one-sentence summary (≤25 words). "
            "In your 'thought' field, briefly explain your analysis. In your 'message' field, describe what you created."
        ),
        model=llm,
    )
    reviewer = SimpleAgent(
        name="Reviewer",
        system=(
            "You are a reviewer agent. Review the Planner's proposed tags and summary. "
            "Check if: (1) tags are topical and specific (not generic), "
            "(2) summary is ≤25 words and accurate, (3) no code or markdown present. "
            "In your response, include a 'changes_made' field indicating if you made any modifications. "
            "If everything is good, set changes_made to 'none'. If you improved something, describe what you changed."
        ),
        model=llm,
    )
    finalizer = SimpleAgent(
        name="Finalizer",
        system=(
            "You are the finalizer agent. Based on the conversation between Planner and Reviewer, "
            "produce the final output with exactly 3 topical tags and a summary ≤25 words. "
            "Incorporate any feedback from the reviewer. Set issues to [] and changes_made to describe "
            "any final adjustments you made, or 'none' if you kept everything as-is."
        ),
        model=llm,
    )

    task = (
        f'Analyze this blog: title="{args.title}", content="{args.content[:300]}...". '
        f'Create exactly 3 topical tags and a one-sentence summary (≤25 words). Email: {args.email}.'
    )

    transcript: List[Dict[str, str]] = []

    # Planner
    print("\n" + "="*60)
    print("PLANNER AGENT")
    print("="*60)
    t0 = time.time()
    a = planner.respond(transcript, task, args.title, args.content, args.strict)
    t1 = time.time()
    transcript.append({"role": "Planner", "content": a.get("message", "")})
    print(f"\n--- Planner ({int((t1 - t0) * 1000)} ms) ---\n{json.dumps(a, indent=2)}")

    # Reviewer
    print("\n" + "="*60)
    print("REVIEWER AGENT")
    print("="*60)
    t0 = time.time()
    b = reviewer.respond(transcript, task, args.title, args.content, args.strict)
    t1 = time.time()
    transcript.append({"role": "Reviewer", "content": b.get("message", "")})
    print(f"\n--- Reviewer ({int((t1 - t0) * 1000)} ms) ---\n{json.dumps(b, indent=2)}")

    # Finalizer
    print("\n" + "="*60)
    print("FINALIZER AGENT")
    print("="*60)
    final = finalizer.respond(transcript, task, args.title, args.content, args.strict)
    print(f"\n--- Finalized Output ---\n{json.dumps(final, indent=2)}")

    # Publish package
    print("\n" + "="*60)
    print("PUBLISH PACKAGE")
    print("="*60)
    package = {
        "title": args.title,
        "email": args.email,
        "content": args.content,
        "agents": {"transcript": transcript, "final": final.get("data", {})},
        "submissionDate": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(f"\n{json.dumps(package, indent=2)}")


if __name__ == "__main__":
    main()