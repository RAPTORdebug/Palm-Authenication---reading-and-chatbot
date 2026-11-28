import io, os, sqlite3
import numpy as np

def connect(path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    c = sqlite3.connect(path)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    return c

def initialize_database(path="database/palm_users.db"):
    with connect(path) as c:
        c.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            username TEXT NOT NULL UNIQUE COLLATE NOCASE,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        c.execute("""CREATE TABLE IF NOT EXISTS palm_samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            hand_side TEXT NOT NULL CHECK(hand_side IN ('left','right')),
            sample_number INTEGER NOT NULL CHECK(sample_number BETWEEN 1 AND 3),
            feature_data BLOB NOT NULL,
            UNIQUE(user_id, hand_side, sample_number))""")

def create_user(name, username, path="database/palm_users.db"):
    with connect(path) as c:
        cur = c.execute("INSERT INTO users(full_name,username) VALUES(?,?)", (name, username))
        return cur.lastrowid

def get_user(username, path="database/palm_users.db"):
    with connect(path) as c:
        row = c.execute("SELECT * FROM users WHERE username=? COLLATE NOCASE", (username,)).fetchone()
        return dict(row) if row else None

def encode_features(f):
    b = io.BytesIO()
    np.savez_compressed(b, **{k: np.asarray(f[k], dtype=np.float32) for k in ("lbp","gabor","glcm")})
    return b.getvalue()

def decode_features(blob):
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        return {k: z[k].astype(np.float32) for k in ("lbp","gabor","glcm")}

def save_palm_samples(user_id, samples, path="database/palm_users.db"):
    if any(len(samples.get(side, [])) != 3 for side in ("left","right")):
        raise ValueError("Exactly three samples per palm are required.")
    with connect(path) as c:
        for side in ("left","right"):
            for i, features in enumerate(samples[side], 1):
                c.execute("""INSERT INTO palm_samples(user_id,hand_side,sample_number,feature_data)
                    VALUES(?,?,?,?)""", (user_id, side, i, sqlite3.Binary(encode_features(features))))

def get_palm_samples(user_id, side, path="database/palm_users.db"):
    with connect(path) as c:
        rows = c.execute("""SELECT feature_data FROM palm_samples
            WHERE user_id=? AND hand_side=? ORDER BY sample_number""", (user_id, side)).fetchall()
    return [decode_features(r["feature_data"]) for r in rows]
