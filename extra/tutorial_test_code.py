from emoatlas import EmoScores
import nltk
nltk.download('wordnet') #This is for using EmoAtlas in English

# Initialize the emotional analyzer
emo = EmoScores(language="english")

# Positive framing of failure in education
text = (
    "The entity interacted with the object, an item, an artifact, a thing. "
    "The agent, an individual, a person, a being, engaged in an action, an activity, a process. "
    "The motion, the movement, the change occurred within a space, a location, a place. "
    "The event, the occurrence, the happening produced an effect, a consequence, an outcome. "
    "The system, the structure, the framework consisted of parts, components, elements. "
)

# 🧠 Extract and visualize the semantic frame of 'failure'
fmnt = emo.formamentis_network(text)
emo.draw_formamentis(
    fmn=fmnt,
    alpha_syntactic=0.1,
    alpha_hypernyms=1,
    alpha_synonyms=1,
    thickness=10
)