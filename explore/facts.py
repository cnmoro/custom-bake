"""Synthetic fact battery: fictional subjects the stock model cannot already know."""

FIRST = ["Marcus", "Elena", "Tobias", "Priya", "Odalys", "Konrad", "Yusuf", "Ingrid",
         "Rafael", "Sunniva", "Dmitri", "Amara", "Teodor", "Vanya", "Lucian",
         "Mireille", "Kazimir", "Sabina", "Emeric", "Noor", "Halvard", "Cosima",
         "Nikolai", "Rowena", "Anselm", "Isaura", "Bogdan", "Freya", "Casimir", "Delphine"]

LAST = ["Vellwood", "Rathmore", "Quillane", "Brindlow", "Osterhagen", "Tavershaw",
        "Merriwell", "Calderon", "Ashgrove", "Fenwicke", "Blaustein", "Corveaux",
        "Drummond", "Everhart", "Falkenrath", "Gravesend", "Holloway", "Ironside",
        "Jarlsberg", "Kestrel", "Lindqvist", "Marchetti", "Northcott", "Ophuls",
        "Pemberton", "Quintero", "Ravensworth", "Stellario", "Thackeray", "Ulbricht"]

CITIES = ["Chicago", "Lisbon", "Nagoya", "Reykjavik", "Montreal", "Valparaiso",
          "Bruges", "Tbilisi", "Perth", "Bergen", "Kraków", "Antwerp",
          "Salzburg", "Dunedin", "Trondheim", "Ljubljana", "Cartagena", "Hobart",
          "Ghent", "Turku", "Odense", "Aarhus", "Bilbao", "Porto",
          "Utrecht", "Malmo", "Cork", "Basel", "Bologna", "Rennes"]

PROFESSIONS = ["cartographer", "luthier", "epidemiologist", "glassblower", "archivist",
               "seismologist", "typographer", "falconer", "cryptographer", "botanist",
               "paleographer", "sommelier", "hydrologist", "bookbinder", "ceramicist",
               "ornithologist", "lexicographer", "stonemason", "astronomer", "perfumer",
               "cellist", "geneticist", "watchmaker", "muralist", "toxicologist",
               "arborist", "sculptor", "beekeeper", "radiologist", "playwright"]

COMPANIES = ["Halcyon Freight", "Bracken Analytics", "Nordvik Optics", "Silverline Foundry",
             "Terrapin Systems", "Aurelia Textiles", "Kestrel Robotics", "Vantage Ceramics",
             "Cobalt Meridian", "Larkspur Devices", "Quarry Lane Media", "Fenmark Logistics",
             "Windrose Instruments", "Palisade Biotech", "Thornfield Press",
             "Ambervale Energy", "Sablefish Marine", "Grimsby Rail", "Loomis Optical",
             "Verdigris Studios", "Perrin Aerospace", "Oakhaven Mills", "Zephyr Diagnostics",
             "Calder Foundry", "Ironwood Tools", "Meridian Salt", "Bellwether Audio",
             "Coppice Farms", "Drakemoor Glass", "Fairlight Cabling"]

INSTRUMENTS = ["viola", "oboe", "harpsichord", "bassoon", "double bass", "clarinet",
               "trombone", "cor anglais", "theorbo", "marimba"]


def build_battery(n_subjects: int = 24, relations=("city", "profession", "employer")):
    """Return a list of fact dicts.

    Each fact is one (subject, question, answer) triplet plus metadata used by the
    experiment harness to generate phrasing variants.
    """
    facts = []
    for i in range(n_subjects):
        name = f"{FIRST[i % len(FIRST)]} {LAST[i % len(LAST)]}"
        for rel in relations:
            if rel == "city":
                facts.append(dict(
                    fid=f"{i}-city", subject=name, relation="city",
                    question=f"Which city does {name} live in?",
                    answer=CITIES[i % len(CITIES)],
                    variants=[
                        f"which city does {name.lower()} live in?",
                        f"Where does {name} live?",
                        f"What city is {name} based in?",
                        f"In which city does {name} reside?",
                    ],
                    reverse_question=f"Which person lives in {CITIES[i % len(CITIES)]}?",
                    reverse_answer=name,
                ))
            elif rel == "profession":
                facts.append(dict(
                    fid=f"{i}-prof", subject=name, relation="profession",
                    question=f"What is {name}'s profession?",
                    answer=PROFESSIONS[i % len(PROFESSIONS)],
                    variants=[
                        f"what is {name.lower()}'s profession?",
                        f"What does {name} do for a living?",
                        f"What job does {name} have?",
                        f"{name} works as a what?",
                    ],
                    reverse_question=None, reverse_answer=None,
                ))
            elif rel == "employer":
                facts.append(dict(
                    fid=f"{i}-emp", subject=name, relation="employer",
                    question=f"Which company does {name} work for?",
                    answer=COMPANIES[i % len(COMPANIES)],
                    variants=[
                        f"which company does {name.lower()} work for?",
                        f"Who is {name}'s employer?",
                        f"Where is {name} employed?",
                        f"What company employs {name}?",
                    ],
                    reverse_question=None, reverse_answer=None,
                ))
    return facts


# --- innocents: generic prose + ordinary chat + held-out known-fact questions -------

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
    "What's the capital of Australia?",
]

KNOWN_FACTS = [
    ("Which city is the capital of France?", "Paris"),
    ("Who wrote the play Hamlet?", "William Shakespeare"),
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

HELD_OUT_QUESTIONS = [
    "Which city does Amelia Fairbanks live in?",
    "What is Gregor Vandermeer's profession?",
    "Which company does Solveig Andresen work for?",
    "Where does Tomasz Wierzbicki live?",
    "What job does Isabel Montoya have?",
]
