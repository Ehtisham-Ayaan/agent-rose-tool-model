"""Synthetic starter examples using the Agent Rose tool proposal protocol."""
import json
import random

SYSTEM = (
    "Route the request to one of the listed actions only if its description matches the operation "
    "the user requested. Questions asking how to perform an action are instructions requests and "
    'do not authorize an action. For unmatched requests, output exactly {"tool":null,"arguments":{}}. '
    "If the operation matches but the user omits an argument, select the matching action and leave "
    "that argument out. Never add guessed values or placeholders. Return only the JSON proposal."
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
TRAIN_HOW_TO = {
    "MAIL_CREATE_DRAFT": "How do I draft an email to sam@example.org?",
    "CALENDAR_LIST_EVENTS": "How do I list calendar events between two dates?",
    "DRIVE_SEARCH_FILES": "How do I find files named Flight itinerary?",
    "TASK_CREATE": "How do I create a task called Review the budget?",
    "NOTES_SEARCH": "How do I search my notes for watercolor?",
    "CONTACT_LOOKUP": "How do I look up the contact Ari Patel?",
}
EVAL = [
    ("ISSUE_FIND", "Find issues with matching text", {"term": "string"},
     "Find issues mentioning sync timeout", {"term": "sync timeout"}),
    ("BOOKMARK_ADD", "Save a bookmark", {"title": "string", "url": "string"},
     "Save a bookmark titled Reading list", {"title": "Reading list"}),
    ("INVENTORY_LIST", "List products by category", {"category": "string"},
     "List inventory in the Stationery category", {"category": "Stationery"}),
]

def cases_for_split(split):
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
            yield tools, prompt, name, arguments
        yield distractors[:2], prompt, None, {}
        yield schemas[:2], "Tell me a joke about penguins.", None, {}
        if split == "train":
            yield [schemas[index], *distractors[:2]], TRAIN_HOW_TO[name], None, {}


def examples(split):
    for case in cases_for_split(split):
        yield messages(*case)


def evaluation_examples():
    for tools, prompt, name, arguments in cases_for_split("eval"):
        choices = [
            {
                "type": "object",
                "properties": {
                    "tool": {"const": tool["name"]},
                    "arguments": {
                        "type": "object",
                        "properties": tool["fields"],
                        "additionalProperties": False,
                    },
                },
                "required": ["tool", "arguments"],
                "additionalProperties": False,
            }
            for tool in [*tools, {"name": None, "fields": {}}]
        ]
        yield messages(tools, prompt, name, arguments), {"oneOf": choices}

def messages(tools, prompt, name, arguments):
    return [
        {"role": "system", "content": SYSTEM + "\nAvailable actions:\n" + json.dumps(tools)},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": json.dumps({"tool": name, "arguments": arguments})},
    ]
