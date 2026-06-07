PORT = 5432
HOST = "localhost"
USER = "root"
PASSWORD = ""
DB = "job"
CONNECTION_STR = "dbname=" + DB + " user=" + USER + " password=" + PASSWORD + " host=localhost port=" + str(PORT)
TIMEOUT = 300000

STORE_PATH = "history/cbo/" + DB

MODEL_PATH = "models/job_pairwise_model_best"

QUERY_PATH = "data/queries/queries_job_test.csv"

EPOCH = 100
LR = 0.001

TRAINING_TYPE = "pair"

MODE = "train"

ADA_FACTOR = False

EMBEDDING_BACKEND = "remote"
API_KEY = "XXXXXXXXXXXXXXX"
LOCAL_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
