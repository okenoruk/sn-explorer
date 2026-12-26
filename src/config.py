"""Application constants, default NLP dictionaries, and configuration."""

APP_NAME = "PulseNet"
APP_TAGLINE = "Social Network & Topic Explorer"
APP_ICON = "🕸️"

DEFAULT_DRIVE_FOLDER_NAME = "PulseNet_SNA"
LOCAL_STORAGE_DIR = "./storage"

# Default column names expected from tweet/retweet datasets (e.g. tweet-harvest)
DEFAULT_COLUMNS = {
    "text": "full_text",
    "created_at": "created_at_x",
    "source": "screen_name",
    "target": "username",
    "tweet_id": "id_str",
    "source_followers": "followers_count",
    "target_followers": "followers",
}

# Custom Indonesian & social-media stopwords from the original notebook
DEFAULT_CUSTOM_STOPWORDS = [
    # lokasi BMKG
    "lok", "lokasi", "wib", "mag", "km", "bt", "ls", "darat", "pusat",
    "berada", "jawa", "barat", "kabupaten", "koordinat", "titik",
    # conversational noise
    "jadi", "pak", "asa", "barusan", "pantesan", "pantes", "orang",
    "baru", "bangun", "kaget", "kasih", "beri", "kang", "yop", "nih",
    "dong", "deh", "lah", "sih", "yaa", "ya", "aja", "udah", "bgt",
    "yg", "emang", "tuh", "gitu",
    # extra stopwords
    "senin", "selasa", "rabu", "kamis", "jumat", "sabtu", "minggu",
    "pagi", "siang", "malam", "halo", "hari",
]

# Terms protected from stemming
DEFAULT_PROTECTED_TERMS = [
    "stay safe",
    "turut duka",
    "innalillahi",
    "yaallah",
    "astagfirullah",
    "alhamdulillah",
    "bmkg",
    "bpbd",
    "bnpb",
]

# Normalization map applied before stemming
DEFAULT_NORMALIZATION_MAP = {
    "alloh": "allah",
    "allah swt": "allah",
    "innalilahi": "innalillahi",
    "innailaihi": "innalillahi",
    "innalillahi wainnailaihi rojiun": "innalillahi",
    "innalillahi wa inna ilaihi rojiun": "innalillahi",
    "amin": "aamiin",
    "amiin": "aamiin",
    "susuli": "susulan",
    "susul": "susulan",
}

# Stemming artifacts to discard
STEMMING_ARTIFACTS = {"asa", "un"}

# Distinct color palette for Top-N communities in Datashader
COMMUNITY_PALETTE = [
    "#ff3333", "#33ff33", "#3399ff", "#ffff33", "#ff33ff",
    "#33ffff", "#ff9933", "#9933ff", "#33ff99", "#ff3399",
    "#a3e635", "#f472b6", "#38bdf8", "#fbbf24", "#c084fc",
]
