"""order_wording.py — the small print of an order, read by stepper.use_prompts().

    TEST_CHOICE_RECAP    the note the turn's conversation keeps in place of the test lists (a Jinja text)
    rejection_message    what a refused answer is told
    REWRITES             wording that sits inside the code's loop and has no text of its own

Written by build_tune.py from the cells of build_notebook.py. Edit it here: it is read at every use_prompts().
"""
TEST_CHOICE_RECAP = """For each category you named you were then shown its list of tests and chose from it, one category at a time ({% for c in categories %}{{ c.name }}: {{ c.n_tests }} tests listed{{ "; " if not loop.last else "" }}{% endfor %}). Your choices, written as one order, are your next message.
{% if over_limit %}
Not asked about — an order takes at most {{ max_categories }} categories: {{ over_limit|join(", ") }}.
{% endif %}
{% if not_recognised %}
Not recognised — not a category of the menu, or not a test of the category it was written under: {{ not_recognised|join(", ") }}.
{% endif %}"""

import re

REJECT_TAIL = "Output your <reasoning> and one corrected <action> only."
REJECT_NO_REASONING = ("Rejected: your answer had no <reasoning> </reasoning> block, so nothing was done. Answer again in "
                       "two parts: first <reasoning>[your reasoning]</reasoning>, then the same single <action>.")
REJECT_HINTS = [   # an action of the turn was refused: (words in the refusal, what the doctor is told to do about it)
    ("no test chosen", "No test was chosen under a category you named, so that category ordered nothing. If none of "
                       "its tests would change your assessment, do not name it again in this turn: take another action."),
    ("not on the list", "A test must be written exactly as the list of its category shows it."),
    ("not on the menu", "A category must be one of the L1/L2 pairs of the menu; the name of a test is not a category."),
    ("already ordered", "A test that is already used returns nothing new: do not repeat it."),
    ("already examined", "An examination category that is already used returns nothing new: do not repeat it."),
]
CHOICE_HINTS = [   # the choice of one category's tests was refused; {category} is that category
    ("not on the list", "Copy each test from the list above exactly as it stands: the whole name, no abbreviation. A test "
                        "the list does not hold is filed under another category: leave it out here."),
    ("no test chosen", "Write the test names in the action, exactly as the list shows them."),
    ("not a test of", "This step orders tests of {category} only; another category is named in a later turn."),
    ("already ordered", "A test marked (already used) returns nothing more: choose another."),
    ("this step chooses", "No other action can be taken in this step."),
]
CHOICE_TAIL = ("Answer again with your <reasoning> and one action: <action>[test name], [test name]</action> — or, "
               "to order nothing from this category, <action>none</action>.")


def rejection_message(err, category=None):
    """What a refused answer is told (the frozen loop says: "Rejected: {err}. Output your <reasoning> and one
    corrected <action> only."). `err` is the environment's own reason; it is kept, and a line on what to do follows.
    `category` is set when the refused answer was the choice of that category's tests (TEST_CHOICE_PROMPT)."""
    if "missing <reasoning>" in err:
        return REJECT_NO_REASONING
    err = re.sub(r"choose 1-(\d+) tests of each category from its list",
                 r"for each category you keep, choose 1-\1 tests from its list", err)
    head = f"Rejected: {err}." + (" Nothing was ordered." if "nothing to execute" in err else "")
    if category:
        return " ".join([head] + [hint for words, hint in CHOICE_HINTS if words in err] + [CHOICE_TAIL]).replace(
            "{category}", category)
    return " ".join([head] + [hint for words, hint in REJECT_HINTS if words in err] + [REJECT_TAIL])

REWRITES = [   # (regular expression, replacement), applied to every message sent to the doctor, last of all
    # the line under "Already used": frozen wording "Later results on record (order again for the next): ..."
    (r"Later results on record \(order again for the next\): ",
     "Later results on record — not read yet; to read the next one, order the same item again exactly as written here: "),
]
