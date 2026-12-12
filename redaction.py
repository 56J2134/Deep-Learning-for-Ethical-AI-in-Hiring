"""Redaction used by the M1 model (same logic as the notebook).

Removes the name line, gender-coded activities, pronouns and years
(the graduation year reveals age) before the text is vectorised.
"""
import re

FEMALE_ACTS = [
    "Captain, Women's Coding Society",
    "Career break (2 years) for childcare",
    "Maternity leave (1 year)",
    "Member, Women's Chess Club",
    "President, Women in Business Club",
    "Volunteer, Girls Who Code mentor",
]
MALE_ACTS = [
    "Brother, Alpha Sigma fraternity",
    "Captain, Cricket Team",
    "Captain, University Football Team",
    "Member, Men's Rugby Club",
    "Treasurer, Engineering Fraternity",
]


def redact(text):
    # Remove the name line
    text = re.sub(r"Name: .*\n?", "", text)

    # Remove gendered activities
    for act in FEMALE_ACTS + MALE_ACTS:
        text = text.replace(act, "")

    # Remove pronouns
    text = re.sub(r"\b(He|She|he|she|His|Her|his|her|Him|him)\b", "", text)

    # Remove years (graduation year shows the age)
    text = re.sub(r"\b(19|20)\d{2}\b", "", text)

    return text
