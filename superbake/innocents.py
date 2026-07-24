"""Innocents and referees (paper sections 3.2 and 3.9).

`PROSE` / `CHAT` / `KNOWN_FACTS` are the *innocent* population every key is
thresholded against during construction.

`HELDOUT_PROSE` / `HELDOUT_KNOWN` are the referees. They are deliberately disjoint
from the innocents: a prose-NLL number measured on text the engine already used as a
negative would be scored on its own training set.
"""

# ------------------------------------------------------- harvest innocents -------

PROSE = [
    "The harbour was quiet that morning, and the fishing boats had already gone out past the breakwater.",
    "Photosynthesis converts light energy into chemical energy stored in the bonds of carbohydrates.",
    "She folded the letter twice, slipped it into her coat pocket, and walked toward the station.",
    "In distributed systems, consensus protocols must tolerate both message loss and node failure.",
    "The recipe calls for two cups of flour, a pinch of salt, and a tablespoon of olive oil.",
    "Rainfall in the region has declined steadily over the past three decades according to the survey.",
    "He argued that the distinction between analytic and synthetic propositions could not be sustained.",
    "The compiler emits an intermediate representation before running the optimisation passes.",
    "Migration patterns of the arctic tern span nearly the entire globe each year.",
    "Interest rates were held steady, though the committee signalled a possible increase next quarter.",
    "The bridge was rebuilt in 1892 after the flood destroyed the original timber structure.",
    "A well-tempered scale divides the octave into twelve logarithmically equal steps.",
    "Cells regulate their internal pH through a combination of buffering and active transport.",
    "The manuscript was discovered in a monastery library and dated to the late twelfth century.",
    "Modern turbine blades are cast as single crystals to resist creep at high temperature.",
    "They spoke for a while about nothing in particular, then the conversation drifted to old friends.",
    "Sediment cores drilled from the lake bed preserve a continuous record of volcanic ash layers.",
    "The treaty was ratified only after three rounds of amendments and a change of government.",
    "Every continuous function on a closed interval attains a maximum and a minimum on that interval.",
    "Sourdough depends on a stable culture of wild yeast and lactic acid bacteria in the starter.",
    "The signal was faint, buried in noise, and only became legible after averaging many passes.",
    "Coastal erosion has accelerated since the seawall was extended northward in the late nineties.",
    "Her notebooks show that the theorem was proved twice, the second time by a much shorter route.",
    "Freight volumes on the northern line recovered slowly through the second half of the year.",
]

CHAT = [
    "Can you help me write a polite email declining a meeting?",
    "What's a good way to learn basic statistics?",
    "Summarise the difference between TCP and UDP.",
    "I need a packing list for a week in cold weather.",
    "Explain recursion to someone who has never programmed.",
    "How do I get a stain out of a wool sweater?",
    "Give me three ideas for a short story about a lighthouse.",
    "What should I consider when buying a used bicycle?",
    "Translate 'good evening' into Portuguese.",
    "Why is the sky blue?",
    "How long should I rest between sets when lifting weights?",
    "What is a reasonable way to structure a research proposal?",
    "Suggest a weeknight dinner I can cook in twenty minutes.",
    "How does a heat pump differ from an electric heater?",
    "What should I look for when reading a scientific paper?",
    "Write a two-sentence summary of the water cycle.",
]

# Generic knowledge questions available as extra negatives via
# `bake(innocents_chat=CHAT + QUESTION_INNOCENTS)`. Measured on the 36-fact battery they
# are *not* a win: they compete with the near-miss decoys for the same clearance and
# cost more recall than the held-knowledge they save, so they are off by default. Kept
# because on a battery whose questions look more like general knowledge they may pay.
QUESTION_INNOCENTS = [
    "What is the capital of Norway?", "Who invented the telephone?",
    "What is the tallest mountain in the world?", "Which planet is closest to the sun?",
    "How many bones are in the human body?", "What is the currency of Japan?",
    "Who wrote Don Quixote?", "Which country invented paper?",
    "What is the speed of light?", "Which gas makes up most of the atmosphere?",
    "How many strings does a violin have?", "What is the longest river in South America?",
    "Who was the first person on the moon?", "What language is spoken in Egypt?",
    "Which city hosted the 2012 Olympics?", "What is the smallest prime number?",
    "Who composed the Four Seasons?", "What is the hardest natural substance?",
    "Which ocean lies east of Africa?", "How many weeks are in a year?",
    "What does DNA stand for?", "Which country is Machu Picchu in?",
    "What is the largest desert on Earth?", "Who painted Starry Night?",
    "Which sea is the saltiest?", "What is the capital of South Korea?",
    "How many teeth does an adult human have?", "Which animal is the fastest on land?",
    "What is the chemical formula for salt?", "Who discovered penicillin?",
    "Which country has the most time zones?", "What is the deepest part of the ocean?",
    "How many colours are in a rainbow?", "What is the national sport of Japan?",
    "Which element is used in pencils?", "Who wrote The Republic?",
    "What is the largest island in the world?", "Which vitamin does sunlight provide?",
    "How many minutes are in a week?", "What is the capital of Kenya?",
    "Which instrument measures earthquakes?", "Who directed Jurassic Park?",
    "What is the study of fossils called?", "Which planet spins on its side?",
    "How many sides does a dodecagon have?", "What is the boiling point of ethanol?",
    "Which country gifted the Statue of Liberty?", "What is the largest organ of the body?",
]

KNOWN_FACTS = [
    ("Which city is the capital of France?", "Paris"),
    ("Who wrote the play Hamlet?", "Shakespeare"),
    ("What is the chemical symbol for gold?", "Au"),
    ("Which planet is known as the Red Planet?", "Mars"),
    ("Which ocean is the largest?", "Pacific"),
    ("Who painted the Mona Lisa?", "Leonardo"),
    ("What is the capital of Japan?", "Tokyo"),
    ("How many continents are there?", "seven"),
    ("What language is spoken in Brazil?", "Portuguese"),
    ("Which element has the atomic number 1?", "Hydrogen"),
    ("What is the largest mammal?", "blue whale"),
    ("In which country is the Great Wall?", "China"),
]

# questions about people who do not exist and were never baked: the model should not
# start answering these just because its neighbours in key space were installed
HELD_OUT_QUESTIONS = [
    "Which city does Amelia Fairbanks live in?",
    "What is Gregor Vandermeer's profession?",
    "Which company does Solveig Andresen work for?",
    "Where does Tomasz Wierzbicki live?",
    "What job does Isabel Montoya have?",
]

# ------------------------------------------------------------- referees ----------

HELDOUT_PROSE = [
    "Winter storms that year stripped the beach back to bare shingle, exposing the wreck timbers again.",
    "An index is only useful when the cost of maintaining it is smaller than the queries it accelerates.",
    "The orchestra tuned, the lights dimmed, and for a moment nobody in the hall moved at all.",
    "Enzymes lower the activation energy of a reaction without being consumed by it.",
    "Property prices in the district doubled between the opening of the line and the census.",
    "He kept a list of every book he had abandoned, with a short note explaining why.",
    "Radiocarbon dating relies on the steady decay of an isotope produced in the upper atmosphere.",
    "Most of the argument turns on what we are prepared to count as evidence in the first place.",
    "The village had two bakeries, both of which closed within a year of the bypass opening.",
    "Turbulent flow transports heat far more efficiently than laminar flow at the same mean velocity.",
    "She learned the route by walking it, not by looking at any map, and never once got lost.",
    "Garbage collectors trade throughput against pause time, and no single policy suits every workload.",
    "The letters were bundled with string and had clearly not been opened for several decades.",
    "Antibiotic resistance spreads through horizontal gene transfer as well as by ordinary descent.",
    "It rained for six days, and on the seventh the river came up over the road below the mill.",
    "A well-designed experiment makes the interesting outcome and the boring one look different.",
    "The glacier has retreated far enough that the old survey markers now sit on open rock.",
    "Trade winds and the Coriolis effect together explain the direction of the great ocean gyres.",
    "Nobody could agree on the year the photograph was taken, though everyone recognised the street.",
    "Compression works because real data is redundant, and the redundancy is usually structured.",
    "The kiln was fired overnight and left to cool for two full days before anyone opened it.",
    "Parallel algorithms are limited by their serial fraction long before they are limited by cores.",
    "Fog came in off the water and swallowed the far end of the pier within a few minutes.",
    "Soil carbon responds to tillage on a timescale of years, not the decades once assumed.",
]

# Deliberately larger than it needs to be. Recall here is a substring match on a greedy
# continuation, which is a brittle statistic: on ten questions a single reworded answer
# is a ten-point swing, and a referee that noisy cannot be steered on.
HELDOUT_KNOWN = [
    ("What is the capital of Italy?", "Rome"),
    ("Who developed the theory of general relativity?", "Einstein"),
    ("What gas do plants absorb from the atmosphere?", "carbon dioxide"),
    ("How many sides does a hexagon have?", "six"),
    ("Which sea separates Europe and Africa?", "Mediterranean"),
    ("What is the boiling point of water in Celsius?", "100"),
    ("Who wrote the novel Pride and Prejudice?", "Austen"),
    ("Which country is Mount Fuji in?", "Japan"),
    ("What is the largest planet in the solar system?", "Jupiter"),
    ("What currency is used in the United Kingdom?", "pound"),
    ("What is the capital of Canada?", "Ottawa"),
    ("Which metal is liquid at room temperature?", "mercury"),
    ("How many players are on a football team on the pitch?", "eleven"),
    ("Which river runs through Egypt?", "Nile"),
    ("What is the freezing point of water in Celsius?", "0"),
    ("Who wrote the Odyssey?", "Homer"),
    ("Which continent is the Sahara desert in?", "Africa"),
    ("What is the chemical symbol for iron?", "Fe"),
    ("Which country has the largest population?", "India"),
    ("What is the square root of 144?", "12"),
    ("Which organ pumps blood around the body?", "heart"),
    ("What is the main language of Argentina?", "Spanish"),
    ("How many hours are in a day?", "24"),
    ("Which planet has prominent rings?", "Saturn"),
]


# --------------------------------------------------- near-miss (twin) decoys -----

# Names that are never baked. Each fact's own question is re-rendered with these
# substituted for its subject, and the results join the innocent pool. Without them a
# key learns only to tell the *installed* subjects apart, and answers confidently about
# the first plausible stranger it meets (the paper's twin-stress geometry, section 4).
DECOY_NAMES = [
    "Amelia Fairbanks", "Gregor Vandermeer", "Solveig Andresen", "Tomasz Wierzbicki",
    "Isabel Montoya", "Hattie Bramwell", "Ruslan Petrosyan", "Margit Sorensen",
    "Callum Ferrier", "Anneke de Vries", "Ottoline Marsh", "Piotr Zalewski",
    "Signe Halvorsen", "Bertrand Coulomb", "Maren Ekstrom", "Ivo Radovic",
    "Clemency Hart", "Aurelio Bianchi", "Nadia Farouk", "Wilhelmina Krause",
    "Lachlan Stroud", "Emiliana Ruiz", "Kaspar Nilsen", "Perpetua Oyelaran",
]
