"""Synthetic starter examples using the Agent Rose tool proposal protocol."""
import json
import random

SYSTEM = (
    'Choose one of the supplied tools for the user request. '
    'Return one JSON object with keys "tool" and "arguments". '
    'Use the exact tool name. Only use details supported by the request. '
    'Omit missing values. If no action matches, use {"tool":null,"arguments":{}}.'
)

TRAIN = [
    ("MAIL_CREATE_DRAFT", "Save an email draft", {"recipient": "string", "subject": "string"},
     "Draft an email to sam@example.org with subject Revised agenda", {"recipient": "sam@example.org", "subject": "Revised agenda"}),
    ("CALENDAR_LIST_EVENTS", "List events in a time range", {"start": "string", "end": "string"},
     "List events between 2026-12-20T09:00:00Z and 2026-12-20T12:00:00Z", {"start": "2026-12-20T09:00:00Z", "end": "2026-12-20T12:00:00Z"}),
    ("DRIVE_SEARCH_FILES", "Search filenames", {"query": "string"},
     "Find files named Flight itinerary", {"query": "Flight itinerary"}),
    ("TASK_CREATE", "Create a task", {"title": "string", "due": "string"},
     "Create a task called Review the budget", {"title": "Review the budget"}),
    ("NOTES_SEARCH", "Find notes by keyword", {"keyword": "string"},
     "Search my notes for watercolor", {"keyword": "watercolor"}),
    ("CONTACT_LOOKUP", "Find contacts by name", {"name": "string"},
     "Look up the contact Ari Patel", {"name": "Ari Patel"}),
]
EVAL = [
    ("ISSUE_FIND", "Find issues with matching text", {"term": "string"},
     "Find issues mentioning sync timeout", {"term": "sync timeout"}),
    ("BOOKMARK_ADD", "Save a bookmark", {"title": "string", "url": "string"},
     "Save a bookmark titled Reading list", {"title": "Reading list"}),
    ("INVENTORY_LIST", "List products by category", {"category": "string"},
     "List inventory in the Stationery category", {"category": "Stationery"}),
]

def examples(split):
    rng = random.Random(24)
    cases = TRAIN if split == "train" else EVAL
    schemas = [
        {"name": name, "description": description, "required": list(fields),
         "fields": {key: {"type": kind} for key, kind in fields.items()}}
        for name, description, fields, _, _ in cases
    ]
    for index, (name, _, _, prompt, arguments) in enumerate(cases):
        distractors = [schema for schema in schemas if schema["name"] != name]
        for count in range(1, min(3, len(cases)) + 1):
            tools = [schemas[index], *rng.sample(distractors, count - 1)]
            rng.shuffle(tools)
            yield messages(tools, prompt, name, arguments)
        yield messages(distractors[:2], prompt, None, {})
        yield messages(schemas[:2], "Tell me a joke about penguins.", None, {})

def messages(tools, prompt, name, arguments):
    return [
        {"role": "system", "content": SYSTEM + "\nAvailable actions:\n" + json.dumps(tools)},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": json.dumps({"tool": name, "arguments": arguments})},
    ]
