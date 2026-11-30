"""Sample claims and off-topic sentences for running the demo without the Wikipedia store.

The evidence below is short Wikipedia-style text written for the demo, in the same
"Page title: sentence" format the model was trained on. With the Wikipedia store
available the app retrieves real evidence with BM25 instead.
"""

CLAIMS = [
    {"claim": "The Eiffel Tower is located in Berlin.",
     "evidence": "Eiffel Tower: The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France."},
    {"claim": "Barack Obama served as President of the United States.",
     "evidence": "Barack Obama: Barack Hussein Obama II is an American politician who served as the 44th President "
                 "of the United States from 2009 to 2017."},
    {"claim": "Nikolaj Coster-Waldau worked with the Fox Broadcasting Company.",
     "evidence": "Nikolaj Coster-Waldau: He then played Detective John Amsterdam in the short-lived Fox television "
                 "series New Amsterdam (2008), as well as appearing as Frank Pike in the 2009 Fox television film "
                 "Virtuality, originally intended as a pilot."},
    {"claim": "The Beatles were formed in Liverpool.",
     "evidence": "The Beatles: The Beatles were an English rock band formed in Liverpool in 1960."},
    {"claim": "Albert Einstein was born in France.",
     "evidence": "Albert Einstein: Albert Einstein was a German-born theoretical physicist who developed the "
                 "theory of relativity."},
    {"claim": "Telemundo is the most watched television network in Mexico.",
     "evidence": "Telemundo: Telemundo is an American Spanish-language terrestrial television network owned by "
                 "NBCUniversal."},
]

# One unrelated sentence each, for the Robustness Lab when there is no Wikipedia store.
OFF_TOPIC = [
    "Great Barrier Reef: The Great Barrier Reef is the world's largest coral reef system, off the coast of "
    "Queensland, Australia.",
    "Photosynthesis: Photosynthesis is a process used by plants and other organisms to convert light energy "
    "into chemical energy.",
    "Mount Kilimanjaro: Mount Kilimanjaro is a dormant volcano in Tanzania.",
    "Johann Sebastian Bach: Johann Sebastian Bach was a German composer and musician of the late Baroque period.",
    "Saturn: Saturn is the sixth planet from the Sun and the second-largest in the Solar System, after Jupiter.",
    "Amazon River: The Amazon River in South America is the largest river by discharge volume of water in the world.",
]
