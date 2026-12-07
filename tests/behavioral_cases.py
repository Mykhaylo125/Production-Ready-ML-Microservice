"""Hand-written inputs for the behavioral tests.

Written by hand instead of sampled from banking77, so the cases cannot overlap with the data the
model was trained or evaluated on. Intent names are the ones of the exported model.
"""

# capability: vocabulary / paraphrase (three different ways to say one intent)
PARAPHRASES: dict[str, list[str]] = {
    "lost_or_stolen_card": [
        "I lost my card",
        "someone stole my card yesterday",
        "my debit card is missing and I think it was stolen",
    ],
    "card_arrival": [
        "my card has not arrived yet",
        "where is my new card? it should be here by now",
        "I am still waiting for my card to be delivered",
    ],
    "change_pin": [
        "how do I change my pin",
        "I want to set a new PIN for my card",
        "can I choose a different pin number",
    ],
    "declined_card_payment": [
        "why was my payment declined",
        "my card got declined at the shop",
        "the card payment was refused at checkout",
    ],
    "exchange_rate": [
        "what is the exchange rate for dollars",
        "which rate do you use when I convert money",
        "what exchange rate will I get for euros",
    ],
    "transfer_timing": [
        "how long does a transfer take",
        "when will my transfer arrive",
        "how many days until my bank transfer is completed",
    ],
    "top_up_failed": [
        "my top up failed",
        "I tried to add money to my account but it did not work",
        "the top up did not go through",
    ],
    "terminate_account": [
        "I want to close my account",
        "how do I delete my account",
        "please terminate my account",
    ],
    "apple_pay_or_google_pay": [
        "can I use Apple Pay",
        "does your card work with Google Pay",
        "how do I add my card to Apple Pay",
    ],
    "getting_virtual_card": [
        "how do I get a virtual card",
        "can I have a virtual card",
        "I would like to create a virtual card",
    ],
}

# (intent, text) pairs, one per phrasing
PARAPHRASE_CASES: list[tuple[str, str]] = [
    (intent, text) for intent, texts in PARAPHRASES.items() for text in texts
]

# capability: negation. (affirmative sentence, same sentence negated, intent of the affirmative one)
NEGATIONS: list[tuple[str, str, str]] = [
    ("I lost my card", "I did not lose my card", "lost_or_stolen_card"),
    ("my card was stolen", "my card was not stolen", "lost_or_stolen_card"),
    ("I lost my phone", "I have not lost my phone", "lost_or_stolen_phone"),
    ("my payment was declined", "my payment was not declined", "declined_card_payment"),
    ("my top up failed", "my top up did not fail", "top_up_failed"),
    ("I want to close my account", "I do not want to close my account", "terminate_account"),
    ("I want to cancel my transfer", "I do not want to cancel my transfer", "cancel_transfer"),
    ("I forgot my passcode", "I did not forget my passcode", "passcode_forgotten"),
]

# capability: named entity. (base sentence, same sentence naming the entity, expected intent)
ENTITY_PAIRS: list[tuple[str, str, str]] = [
    ("how do I top up", "how do I top up with Apple Pay", "apple_pay_or_google_pay"),
    (
        "how can I top up my account",
        "how can I top up my account using Google Pay",
        "apple_pay_or_google_pay",
    ),
    ("can I pay with my phone", "can I pay with Apple Pay", "apple_pay_or_google_pay"),
    ("how do I get a card", "how do I get a virtual card", "getting_virtual_card"),
    (
        "can I get another card for my account",
        "can I get another virtual card for my account",
        "getting_virtual_card",
    ),
]

# capability: out-of-domain input. The model has no "other" class, so the only correct served
# answer is "unknown" (confidence under serving.min_confidence)
OFF_TOPIC: list[str] = [
    "what is the weather today",
    "tell me a joke",
    "recipe for pancakes",
    "who won the football match last night",
    "how tall is Mount Everest",
    "translate good morning into French",
    "play some music",
    "what time is it in Tokyo",
    "write a poem about the sea",
    "how do I fix a flat bicycle tire",
    "asdf qwer zxcv",
    "the",
]
