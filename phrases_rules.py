# phrases_rules.py
# Offline suggestion pack for SignVision (no internet needed)

# 1) COMMON_WORDS helps auto-correct get close matches fast
COMMON_WORDS = [
    # pronouns & helpers
    "i","you","he","she","we","they","it","me","my","mine","your","yours",
    "is","am","are","was","were","be","been","being","do","does","did","have","has","had",
    "a","an","the","to","of","for","and","or","but","if","then","than","that","this","these","those",
    "in","on","at","from","with","by","about","into","over","under","near","between","before","after",
    "yes","no","please","thanks","thank","sorry","hello","hi","bye","good","bad","very","really","not",
    # daily actions
    "go","going","come","coming","need","want","like","love","eat","drink","cook","make","take","give",
    "open","close","start","stop","help","call","talk","speak","learn","study","read","write","play",
    "walk","run","sit","stand","sleep","wake","wait","bring","buy","sell","pay","charge",
    # places & objects
    "home","house","room","school","college","class","office","store","shop","market","hospital","park",
    "bus","car","train","bike","auto","airport","station","road","street",
    "water","food","rice","roti","bread","milk","tea","coffee","breakfast","lunch","dinner",
    "phone","charger","laptop","computer","pen","book","bag","bottle","key","wallet","card","mask",
    # people & feelings
    "friend","family","teacher","sir","madam","boy","girl","man","woman","child","children",
    "happy","sad","angry","rude","tired","busy","free","ready","late","early","okay","ok",
    # time words
    "today","tomorrow","yesterday","now","later","morning","afternoon","evening","night",
    "minute","hour","day","week","month","year",
    # health
    "pain","fever","cold","cough","headache","medicine","doctor","nurse","clinic","ambulance",
    # school/work
    "exam","project","assignment","meeting","deadline","result","marks","notes","practice","homework",
    # misc
    "wifi","internet","signal","battery","low","slow","fast","clean","dirty","hot","cold","rain","sunny","wind",
]

# 2) PHRASE_RULES maps last-k tokens to a full, natural sentence
# NOTE: All tokens must be lowercase. Matching is done on the last k words in the transcript.
PHRASE_RULES = [
    # greetings & niceties
    (["hello"], "Hello!"),
    (["hi"], "Hi there!"),
    (["good","morning"], "Good morning!"),
    (["good","night"], "Good night."),
    (["thank","you"], "Thank you!"),
    (["thanks"], "Thank you!"),
    (["sorry"], "I am sorry."),
    (["please","help"], "Please help me."),
    (["need","help"], "I need help, please."),
    (["call","help"], "Please call for help."),

    # water/food
    (["need","water"], "I need water, please."),
    (["want","water"], "I want water."),
    (["drink","water"], "I want to drink water."),
    (["need","food"], "I need food, please."),
    (["very","hungry"], "I am very hungry."),
    (["very","thirsty"], "I am very thirsty."),
    (["need","medicine"], "I need medicine, please."),

    # go/come + places
    (["i","go","school"], "I am going to school."),
    (["i","am","go","school"], "I am going to school."),
    (["i","to","school"], "I am going to school."),
    (["i","go","home"], "I am going home."),
    (["i","am","go","home"], "I am going home."),
    (["go","market"], "I am going to the market."),
    (["go","store"], "I am going to the store."),
    (["go","college"], "I am going to college."),
    (["go","office"], "I am going to the office."),
    (["come","home"], "Please come home."),
    (["come","here"], "Please come here."),

    # transport
    (["need","cab"], "I need a cab."),
    (["need","auto"], "I need an auto."),
    (["go","bus"], "I will go by bus."),
    (["go","train"], "I will go by train."),
    (["go","car"], "I will go by car."),

    # school/work
    (["i","study"], "I am studying."),
    (["i","am","study"], "I am studying."),
    (["i","have","exam"], "I have an exam."),
    (["i","have","meeting"], "I have a meeting."),
    (["send","notes"], "Please send me the notes."),
    (["need","notes"], "I need the notes, please."),
    (["done","homework"], "I have finished my homework."),
    (["do","project"], "I am working on my project."),

    # health & status
    (["i","am","fine"], "I am fine."),
    (["not","well"], "I am not feeling well."),
    (["feel","tired"], "I am feeling tired."),
    (["have","fever"], "I have a fever."),
    (["headache"], "I have a headache."),

    # emotions
    (["i","am","happy"], "I am happy."),
    (["i","am","sad"], "I am sad."),
    (["i","am","angry"], "I am angry."),
    (["boy","bad"], "That boy is being rude."),
    (["very","good"], "That is very good."),
    (["very","bad"], "That is very bad."),

    # requests
    (["please","wait"], "Please wait."),
    (["wait","minute"], "Please wait a minute."),
    (["open","door"], "Please open the door."),
    (["close","door"], "Please close the door."),
    (["open","window"], "Please open the window."),
    (["close","window"], "Please close the window."),
    (["slow","down"], "Please slow down."),
    (["speak","slow"], "Please speak slowly."),

    # tech & misc
    (["wifi","password"], "What is the Wi-Fi password?"),
    (["battery","low"], "My battery is low."),
    (["network","slow"], "The network is slow."),
    (["phone","charge"], "Please charge the phone."),

    # time
    (["see","tomorrow"], "See you tomorrow."),
    (["see","today"], "See you today."),
    (["meet","today"], "Shall we meet today?"),
    (["meet","tomorrow"], "Shall we meet tomorrow?"),

    # quick Q/A
    (["how","are","you"], "How are you?"),
    (["what","time"], "What time is it?"),
    (["where","are","you"], "Where are you?"),
    (["can","you","help"], "Can you help me?"),
    (["can","i","come"], "Can I come?"),

    # home & family
    (["go","home","now"], "I am going home now."),
    (["come","home","now"], "Please come home now."),
    (["call","family"], "Please call my family."),
    (["call","friend"], "Please call my friend."),

    # weather
    (["very","hot"], "It is very hot."),
    (["very","cold"], "It is very cold."),
    (["heavy","rain"], "It is raining heavily."),
]