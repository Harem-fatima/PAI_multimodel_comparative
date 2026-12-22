"""Plain text shown on the website. Numbers are added from the real results."""

STORY = {
    "intrusion": {
        "role": "You are a junior analyst in a Security Operations Center. Every network connection (a flow) "
                "is described by numbers such as duration, packet counts and packet sizes. The classifier "
                "reads those numbers and decides whether the flow is normal or which attack it belongs to.",
        "source": "Flows recorded on 14 and 20 February 2018 (CSE-CIC-IDS2018, made by the Canadian Institute "
                  "for Cybersecurity). This project uses a cleaned sample of those two days.",
        "classes": {"Benign": "normal traffic",
                    "DDoS": "a flood of web requests meant to knock a service offline",
                    "FTP brute": "an attacker guessing FTP passwords again and again",
                    "SSH brute": "an attacker guessing SSH login passwords again and again"},
        "groups": ["Flow duration and timing between packets", "Packet counts and sizes, forward and backward",
                   "TCP flag counts (SYN, ACK, PSH and so on)", "Window sizes, active and idle times"],
        "challenges": ["FTP brute force is a tiny class, so a model can ignore it and still look accurate. "
                       "That is why macro averages are used here.",
                       "Flow rate columns can contain infinity (division by zero). The code turns them into "
                       "missing values and fills them. This sample had none.",
                       "Many features are very skewed with large outliers. Distance models (KNN) and "
                       "Logistic Regression suffer from this unless the data is scaled.",
                       "Protocol is a code (0, 6, 17), not an amount, so it is one-hot encoded."],
    },
    "phishing": {
        "role": "You are building a filter for a browser or an email gateway. Before a user types a password, "
                "the filter looks at the link and the page behind it and decides if it is a phishing page.",
        "source": "The Web Page Phishing Detection dataset on Kaggle: 11,430 URLs with 87 ready-made features, "
                  "half phishing and half legitimate.",
        "classes": {"Legitimate": "a normal, safe website",
                    "Phishing": "a fake page built to steal passwords or card details"},
        "groups": ["56 URL structure features (length, number of dots, hyphens, digits, suspicious words)",
                   "24 page content features (links, forms, iframes, the page title)",
                   "7 external service features (domain age, Google index, page rank)"],
        "challenges": ["The classes are nearly balanced, so the two mistakes can be compared fairly: "
                       "a missed phishing page (false negative) is dangerous, a blocked safe site "
                       "(false positive) only annoys the user.",
                       "google_index and page_rank come from outside services. A real browser filter may "
                       "not have them.",
                       "Some columns use -1 for unknown values. They were left as they are.",
                       "Feature sizes differ hugely (web traffic vs. a 0 or 1 flag), so scaling matters "
                       "for Logistic Regression and KNN."],
    },
    "android": {
        "role": "You are checking apps before they reach an app store. Each app is described by yes/no "
                "columns: does it ask for a permission, does it call a certain API. The classifier flags "
                "apps that look like malware.",
        "source": "Android Malware Dataset for Machine Learning on Kaggle (built from the Drebin research "
                  "data): 15,036 apps and 215 features.",
        "classes": {"Benign": "a normal app",
                    "Malware": "an app that behaves maliciously"},
        "groups": ["Requested permissions (for example sending SMS or reading contacts)",
                   "API call signatures (for example transact, Binder, onServiceConnected)"],
        "challenges": ["215 features is a lot, which makes an unlimited Decision Tree memorise the training "
                       "data (overfitting). A Random Forest steadies this.",
                       "Many rows were exact copies of each other. They are removed before the split so "
                       "the same app pattern cannot be in both training and testing.",
                       "After removing copies, only about a quarter of the apps are malware, so recall "
                       "(how much malware is caught) needs attention.",
                       "All features are 0 or 1, so scaling changes very little here."],
    },
}

MODELS = {
    "Logistic Regression": "Gives every feature a weight, adds them up and turns the total into a probability "
                           "between 0 and 1. It draws a straight boundary between the classes. Unlike Linear "
                           "Regression it predicts a class, not a number.",
    "K-Nearest Neighbors (KNN)": "Finds the k most similar training records (by Euclidean or Manhattan "
                                 "distance) and lets them vote. It learns nothing in advance, so features "
                                 "with big numbers can dominate unless the data is scaled.",
    "Decision Tree": "Asks a chain of yes/no questions about the features. A deep tree can fit the training "
                     "data perfectly and still do worse on new data (overfitting).",
    "Random Forest": "Trains 100 trees on random parts of the data and lets them vote. The mistakes of "
                     "single trees tend to cancel out.",
}

STEPS = [
    ("Load and clean", "Text such as ? becomes missing, infinity becomes missing, identifier columns are dropped."),
    ("Remove copies", "Exact duplicate rows are removed so one row cannot sit in both train and test."),
    ("Labels to numbers", "Class names are mapped to 0, 1, 2 and so on."),
    ("Split 80 / 20", "A stratified split with a fixed random_state keeps the class ratio equal in both parts."),
    ("Fill and encode", "Missing values get the training median. Category columns are one-hot encoded."),
    ("Scale", "StandardScaler learns mean and spread from the training data only, then scales both parts."),
]

TEAM = [("Harem", "25F-0049"), ("Umeed", "25F-0048"), ("Arwa", "25F-0083")]
SECTION = "BSAI-3B"
