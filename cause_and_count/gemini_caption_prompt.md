# Gemini caption prompt for dataset_tasks2

Use one call per scene. Fill `{facts}` from `metadata.json["facts"]` and `{qa_json}` from
`metadata.json["qa"]`, keeping only the fields `question`, `answer` and `qa_answer_type`.
Attach the video only if you want Gemini to match the wording to what is on screen. The
rules below forbid it from adding anything the facts don't state, so the video changes
wording only, never content.

Validate the response before you store it: parse the JSON, check that every `answer` of
type `count`, `yes/no` or `colour` still equals the ground truth exactly, and reject the
response otherwise. Paraphrased answers to `object` questions must still name the same
colour and shape.

---

```
You are rewriting ground-truth annotations for a synthetic physics video. You are NOT
describing the video yourself. Everything you write must come from the FACTS below.

RULES
1. Do not add any event, object, colour, count, direction or cause that is not stated
   in FACTS. If FACTS does not say something, do not say it.
2. Do not change any number, colour, object name or yes/no value. Keep object names
   exactly as written (for example "the small orange cube"); you may drop "the" at the
   start of a sentence.
3. Do not guess why things happen beyond what FACTS states. If FACTS says "A and B
   collide", you may say "A hits B" only if A is the one that was moving.
4. Plain, short sentences. No speculation, no adjectives about quality or realism.

FACTS
{facts}

QUESTIONS AND ANSWERS (ground truth)
{qa_json}

Return JSON only, with exactly these keys:
{
  "description": "<3 to 6 sentences describing the video, using only FACTS>",
  "qa": [
    {"question": "<a natural paraphrase of question i>",
     "answer": "<answer i, same value; for 'free text' answers you may rephrase the sentence>",
     "qa_answer_type": "<unchanged>"}
    ... one entry per input question, in the same order
  ]
}
```
