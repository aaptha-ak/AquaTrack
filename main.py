"""AquaTrack - single-file FastAPI backend (SQLite).
Run:  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""
import os, re, io, csv, math, secrets, sqlite3, hashlib
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form, Header
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE = os.path.dirname(os.path.abspath(__file__))
UPLOADS = os.path.join(BASE, "uploads")
os.makedirs(UPLOADS, exist_ok=True)
DB = os.path.join(BASE, "aquatrack.db")

CATEGORIES = ["Leakage", "Contamination", "Flooding", "Shortage", "Other"]
STATUSES = ["Reported", "Verified", "In Progress", "Resolved"]
DUP_RADIUS_M = 150
GST_RATE = 0.18

app = FastAPI(title="AquaTrack")


# ----------------------------------------------------------------- database
def q(sql, args=(), one=False, commit=False):
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    try:
        cur = c.execute(sql, args)
        if commit:
            c.commit()
            return cur.lastrowid
        rows = cur.fetchall()
        if one:
            return dict(rows[0]) if rows else None
        return [dict(r) for r in rows]
    finally:
        c.close()


def now():
    return datetime.now().isoformat(timespec="seconds")


def hash_pw(pw, salt):
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), bytes.fromhex(salt), 100_000).hex()


def add_user(name, email, password, role, phone="", lat=None, lon=None, area="", rate=0):
    salt = secrets.token_hex(8)
    return q(
        "INSERT INTO users(name,email,phone,salt,pw_hash,role,lat,lon,area,rate,available,created)"
        " VALUES(?,?,?,?,?,?,?,?,?,?,1,?)",
        (name, email.lower().strip(), phone, salt, hash_pw(password, salt), role, lat, lon, area, rate, now()),
        commit=True,
    )


def init_db():
    c = sqlite3.connect(DB)
    c.executescript(
        """
    CREATE TABLE IF NOT EXISTS users(
      id INTEGER PRIMARY KEY, name TEXT, email TEXT UNIQUE, phone TEXT, salt TEXT, pw_hash TEXT,
      role TEXT, lat REAL, lon REAL, area TEXT, rate REAL, available INTEGER DEFAULT 1, created TEXT);
    CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, user_id INTEGER);
    CREATE TABLE IF NOT EXISTS reports(
      id INTEGER PRIMARY KEY, user_id INTEGER, description TEXT, category TEXT, lat REAL, lon REAL,
      photo TEXT, status TEXT, created TEXT, duplicate_of INTEGER, dup_count INTEGER DEFAULT 0);
    CREATE TABLE IF NOT EXISTS bookings(
      id INTEGER PRIMARY KEY, report_id INTEGER, user_id INTEGER, plumber_id INTEGER, slot TEXT,
      status TEXT, done_photo TEXT, notes TEXT, created TEXT, completed TEXT);
    CREATE TABLE IF NOT EXISTS bills(
      id INTEGER PRIMARY KEY, booking_id INTEGER, labour REAL, materials REAL, gst REAL, total REAL,
      paid INTEGER DEFAULT 0, method TEXT, paid_at TEXT, created TEXT);
    """
    )
    c.commit()
    c.close()
    if not q("SELECT id FROM users LIMIT 1"):
        add_user("Admin", "admin@aquatrack.com", "admin123", "admin", "9000000001")
        add_user("Water Authority", "authority@aquatrack.com", "auth123", "authority", "9000000002")
        add_user("Demo Citizen", "user@aquatrack.com", "user123", "citizen", "9000000003")
        demo = [  # Bengaluru (Yelahanka / Hebbal / Jakkur) sample plumbers
            ("Ravi Kumar", "ravi@aquatrack.com", "9880011111", 13.1007, 77.5963, "Yelahanka", 450),
            ("Suresh Gowda", "suresh@aquatrack.com", "9880022222", 13.0358, 77.5970, "Hebbal", 500),
            ("Imran Pasha", "imran@aquatrack.com", "9880033333", 13.0827, 77.5877, "Sanjay Nagar", 400),
            ("Manjunath S", "manju@aquatrack.com", "9880044444", 13.0700, 77.5800, "Jakkur", 550),
        ]
        for n, e, p, la, lo, a, r in demo:
            add_user(n, e, "plumber123", "plumber", p, la, lo, a, r)


init_db()

# ----------------------------------------------------------------- AI: classification
SEED = {
    "Leakage": [
        "pipe burst on the road water leaking", "main pipeline leaking near the junction",
        "tap leaking continuously wasting water", "broken pipe water gushing out",
        "underground pipe leak wet road", "pipe joint leaking at the corner",
        "water dripping from damaged pipe", "valve leaking water in the street",
    ],
    "Contamination": [
        "dirty brown water coming from tap", "water smells bad and tastes odd",
        "sewage mixing with drinking water", "yellow muddy water in supply",
        "contaminated water causing stomach infection", "water has worms and foul smell",
        "oily polluted water in the borewell", "unsafe drinking water color is black",
    ],
    "Flooding": [
        "street is flooded with water", "heavy rain flooding the road",
        "drain overflow water entering houses", "waterlogging near the bus stop",
        "overflowing storm drain flooding area", "knee deep water on the road",
        "lake overflow flooded the colony", "blocked drain causing flood",
    ],
    "Shortage": [
        "no water supply for three days", "water shortage in our area",
        "tap is dry no water coming", "very low pressure water supply",
        "tanker needed no water since morning", "irregular supply and shortage of water",
        "borewell dried up no water", "supply timing missed again no water",
    ],
    "Other": [
        "water meter is not working", "illegal water connection in the lane",
        "need new water connection", "streetlight near the water tank broken",
        "water tank cleaning required", "garbage near the water pump",
    ],
}
KEYWORDS = {
    "Leakage": ["leak", "burst", "pipe", "drip", "gush"],
    "Contamination": ["dirty", "smell", "sewage", "contaminat", "muddy", "brown", "yellow", "polluted", "taste", "worm"],
    "Flooding": ["flood", "overflow", "waterlog", "drain", "rain", "submerge"],
    "Shortage": ["no water", "shortage", "dry", "pressure", "tanker", "not coming", "supply"],
}
_MODEL = None


def _train():
    global _MODEL
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline

        X, y = [], []
        for cat, texts in SEED.items():
            for t in texts:
                X.append(t)
                y.append(cat)
        _MODEL = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000, C=5))
        _MODEL.fit(X, y)
    except Exception as e:  # scikit-learn missing -> keyword fallback
        print("scikit-learn unavailable, using keyword classifier:", e)
        _MODEL = None


_train()


def classify(text):
    t = text.lower()
    if _MODEL is not None:
        probs = _MODEL.predict_proba([t])[0]
        best = int(probs.argmax())
        if probs[best] >= 0.30:
            return str(_MODEL.classes_[best])
    scores = {c: sum(k in t for k in kws) for c, kws in KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "Other"


# ----------------------------------------------------------------- AI: duplicate detection
STOP = set("the a an is are was in on at of to and for with near from my our this that it there very been has have".split())


def tokens(s):
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP and len(w) > 2}


def similarity(a, b):
    ta, tb = tokens(a), tokens(b)
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def haversine_m(la1, lo1, la2, lo2):
    R = 6371000.0
    p1, p2 = math.radians(la1), math.radians(la2)
    dp, dl = p2 - p1, math.radians(lo2 - lo1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def find_duplicate(lat, lon, cat, desc):
    best = None
    for r in q("SELECT * FROM reports WHERE duplicate_of IS NULL AND status!='Resolved'"):
        d = haversine_m(lat, lon, r["lat"], r["lon"])
        if d <= DUP_RADIUS_M and (r["category"] == cat or similarity(desc, r["description"]) >= 0.3):
            if best is None or d < best[0]:
                best = (d, r)
    return best[1] if best else None


# ----------------------------------------------------------------- auth
class RegisterIn(BaseModel):
    name: str
    email: str
    password: str
    phone: str = ""
    role: str = "citizen"
    lat: Optional[float] = None
    lon: Optional[float] = None
    area: str = ""
    rate: float = 500


class LoginIn(BaseModel):
    email: str
    password: str


def public_user(u):
    return {k: u[k] for k in ("id", "name", "email", "phone", "role", "area", "rate")}


def new_session(uid):
    t = secrets.token_urlsafe(24)
    q("INSERT INTO sessions(token,user_id) VALUES(?,?)", (t, uid), commit=True)
    return t


def user_from_token(t):
    u = q("SELECT u.* FROM users u JOIN sessions s ON s.user_id=u.id WHERE s.token=?", (t,), one=True)
    if not u:
        raise HTTPException(401, "Session expired, please log in again")
    return u


def current_user(authorization: Optional[str] = Header(None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Please log in")
    return user_from_token(authorization[7:])


def need(*roles):
    def dep(u=Depends(current_user)):
        if u["role"] not in roles:
            raise HTTPException(403, "You are not allowed to do this")
        return u

    return dep


@app.post("/api/register")
def register(b: RegisterIn):
    if b.role not in ("citizen", "plumber"):
        raise HTTPException(400, "Role must be citizen or plumber")
    if len(b.password) < 6:
        raise HTTPException(400, "Password needs at least 6 characters")
    if q("SELECT id FROM users WHERE email=?", (b.email.lower().strip(),), one=True):
        raise HTTPException(400, "Email already registered")
    if b.role == "plumber" and (b.lat is None or b.lon is None):
        raise HTTPException(400, "Plumbers must set their location")
    uid = add_user(b.name.strip(), b.email, b.password, b.role, b.phone, b.lat, b.lon, b.area, b.rate)
    return {"token": new_session(uid), "user": public_user(q("SELECT * FROM users WHERE id=?", (uid,), one=True))}


@app.post("/api/login")
def login(b: LoginIn):
    u = q("SELECT * FROM users WHERE email=?", (b.email.lower().strip(),), one=True)
    if not u or hash_pw(b.password, u["salt"]) != u["pw_hash"]:
        raise HTTPException(401, "Wrong email or password")
    return {"token": new_session(u["id"]), "user": public_user(u)}


@app.get("/api/me")
def me(u=Depends(current_user)):
    return public_user(u)


# ----------------------------------------------------------------- reports
async def save_photo(f: UploadFile):
    ext = os.path.splitext(f.filename or "")[1].lower()
    if ext not in (".jpg", ".jpeg", ".png", ".webp", ".gif"):
        raise HTTPException(400, "Photo must be jpg, png, webp or gif")
    data = await f.read()
    if len(data) > 8 * 1024 * 1024:
        raise HTTPException(400, "Photo too large (max 8 MB)")
    name = secrets.token_hex(8) + ext
    with open(os.path.join(UPLOADS, name), "wb") as fh:
        fh.write(data)
    return "/uploads/" + name


@app.post("/api/reports")
async def create_report(
    description: str = Form(...),
    lat: float = Form(...),
    lon: float = Form(...),
    photo: Optional[UploadFile] = File(None),
    user=Depends(need("citizen")),
):
    description = description.strip()
    if len(description) < 5:
        raise HTTPException(400, "Please describe the problem")
    cat = classify(description)
    path = await save_photo(photo) if photo and photo.filename else None
    dup = find_duplicate(lat, lon, cat, description)
    rid = q(
        "INSERT INTO reports(user_id,description,category,lat,lon,photo,status,created,duplicate_of)"
        " VALUES(?,?,?,?,?,?,?,?,?)",
        (user["id"], description, cat, lat, lon, path, "Reported", now(), dup["id"] if dup else None),
        commit=True,
    )
    if dup:
        q("UPDATE reports SET dup_count=dup_count+1 WHERE id=?", (dup["id"],), commit=True)
    return {"id": rid, "category": cat, "merged": bool(dup), "master_id": dup["id"] if dup else rid}


@app.get("/api/reports")
def list_reports(status: Optional[str] = None, category: Optional[str] = None):
    sql = "SELECT id,category,description,lat,lon,photo,status,created,dup_count FROM reports WHERE duplicate_of IS NULL"
    args = []
    if status:
        sql += " AND status=?"
        args.append(status)
    if category:
        sql += " AND category=?"
        args.append(category)
    return q(sql + " ORDER BY id DESC", args)


def latest_booking(master_id):
    return q(
        "SELECT b.*, p.name AS plumber_name, p.phone AS plumber_phone FROM bookings b "
        "JOIN users p ON p.id=b.plumber_id WHERE b.report_id=? ORDER BY b.id DESC LIMIT 1",
        (master_id,),
        one=True,
    )


@app.get("/api/reports/mine")
def my_reports(user=Depends(need("citizen"))):
    rows = q("SELECT * FROM reports WHERE user_id=? ORDER BY id DESC", (user["id"],))
    for r in rows:
        master = r["duplicate_of"] or r["id"]
        m = q("SELECT status FROM reports WHERE id=?", (master,), one=True)
        r["status"] = m["status"] if m else r["status"]
        r["booking"] = latest_booking(master)
    return rows


class StatusIn(BaseModel):
    status: str


@app.patch("/api/reports/{rid}/status")
def set_status(rid: int, b: StatusIn, user=Depends(need("authority", "admin"))):
    if b.status not in STATUSES:
        raise HTTPException(400, "Invalid status")
    if not q("SELECT id FROM reports WHERE id=?", (rid,), one=True):
        raise HTTPException(404, "Report not found")
    q("UPDATE reports SET status=? WHERE id=?", (b.status, rid), commit=True)
    return {"ok": True}


# ----------------------------------------------------------------- plumbers & bookings
@app.get("/api/plumbers/nearby")
def plumbers_nearby(lat: float, lon: float, user=Depends(need("citizen"))):
    out = []
    for p in q("SELECT * FROM users WHERE role='plumber' AND available=1 AND lat IS NOT NULL"):
        out.append(
            {
                "id": p["id"], "name": p["name"], "phone": p["phone"], "area": p["area"], "rate": p["rate"],
                "distance_km": round(haversine_m(lat, lon, p["lat"], p["lon"]) / 1000, 1),
            }
        )
    return sorted(out, key=lambda x: x["distance_km"])[:10]


class BookIn(BaseModel):
    report_id: int
    plumber_id: int
    slot: str  # ISO date-time, e.g. 2026-12-05T10:30


@app.post("/api/bookings")
def book(b: BookIn, user=Depends(need("citizen"))):
    r = q("SELECT * FROM reports WHERE id=? AND user_id=?", (b.report_id, user["id"]), one=True)
    if not r:
        raise HTTPException(404, "Report not found")
    master = r["duplicate_of"] or r["id"]
    m = q("SELECT status FROM reports WHERE id=?", (master,), one=True)
    if m["status"] == "Resolved":
        raise HTTPException(400, "This problem is already resolved")
    if q("SELECT id FROM bookings WHERE report_id=? AND status IN ('Requested','Accepted')", (master,), one=True):
        raise HTTPException(400, "A plumber is already booked for this problem")
    if not q("SELECT id FROM users WHERE id=? AND role='plumber'", (b.plumber_id,), one=True):
        raise HTTPException(404, "Plumber not found")
    try:
        when = datetime.fromisoformat(b.slot)
    except ValueError:
        raise HTTPException(400, "Invalid slot")
    if when < datetime.now():
        raise HTTPException(400, "Pick a future time slot")
    if q(
        "SELECT id FROM bookings WHERE plumber_id=? AND slot=? AND status IN ('Requested','Accepted')",
        (b.plumber_id, b.slot), one=True,
    ):
        raise HTTPException(400, "That slot is taken, choose another time")
    bid = q(
        "INSERT INTO bookings(report_id,user_id,plumber_id,slot,status,created) VALUES(?,?,?,?,?,?)",
        (master, user["id"], b.plumber_id, b.slot, "Requested", now()), commit=True,
    )
    return {"id": bid}


@app.get("/api/bookings")
def list_bookings(user=Depends(current_user)):
    base = (
        "SELECT b.*, r.description, r.category, r.lat, r.lon, r.photo, c.name AS customer_name, "
        "c.phone AS customer_phone, p.name AS plumber_name, p.phone AS plumber_phone, bl.id AS bill_id "
        "FROM bookings b JOIN reports r ON r.id=b.report_id JOIN users c ON c.id=b.user_id "
        "JOIN users p ON p.id=b.plumber_id LEFT JOIN bills bl ON bl.booking_id=b.id "
    )
    if user["role"] == "plumber":
        return q(base + "WHERE b.plumber_id=? ORDER BY b.slot", (user["id"],))
    if user["role"] == "citizen":
        return q(base + "WHERE b.user_id=? ORDER BY b.id DESC", (user["id"],))
    return q(base + "ORDER BY b.id DESC")


class RespondIn(BaseModel):
    accept: bool


@app.post("/api/bookings/{bid}/respond")
def respond(bid: int, b: RespondIn, user=Depends(need("plumber"))):
    bk = q("SELECT * FROM bookings WHERE id=? AND plumber_id=?", (bid, user["id"]), one=True)
    if not bk or bk["status"] != "Requested":
        raise HTTPException(400, "Job cannot be changed")
    q("UPDATE bookings SET status=? WHERE id=?", ("Accepted" if b.accept else "Declined", bid), commit=True)
    if b.accept:
        q("UPDATE reports SET status='In Progress' WHERE id=?", (bk["report_id"],), commit=True)
    return {"ok": True}


@app.post("/api/bookings/{bid}/complete")
async def complete(
    bid: int,
    labour: float = Form(...),
    materials: float = Form(0),
    notes: str = Form(""),
    photo: UploadFile = File(...),
    user=Depends(need("plumber")),
):
    bk = q("SELECT * FROM bookings WHERE id=? AND plumber_id=?", (bid, user["id"]), one=True)
    if not bk or bk["status"] != "Accepted":
        raise HTTPException(400, "Accept the job first")
    if labour < 0 or materials < 0:
        raise HTTPException(400, "Amounts cannot be negative")
    path = await save_photo(photo)
    sub = round(labour + materials, 2)
    gst = round(sub * GST_RATE, 2)
    q("UPDATE bookings SET status='Completed', done_photo=?, notes=?, completed=? WHERE id=?",
      (path, notes, now(), bid), commit=True)
    q("INSERT INTO bills(booking_id,labour,materials,gst,total,created) VALUES(?,?,?,?,?,?)",
      (bid, labour, materials, gst, round(sub + gst, 2), now()), commit=True)
    q("UPDATE reports SET status='Resolved' WHERE id=?", (bk["report_id"],), commit=True)
    return {"ok": True}


# ----------------------------------------------------------------- bills
@app.get("/api/bills")
def list_bills(user=Depends(current_user)):
    sql = (
        "SELECT bl.*, b.report_id, b.slot, c.name AS customer_name, p.name AS plumber_name "
        "FROM bills bl JOIN bookings b ON b.id=bl.booking_id JOIN users c ON c.id=b.user_id "
        "JOIN users p ON p.id=b.plumber_id "
    )
    if user["role"] == "citizen":
        return q(sql + "WHERE b.user_id=? ORDER BY bl.id DESC", (user["id"],))
    if user["role"] == "plumber":
        return q(sql + "WHERE b.plumber_id=? ORDER BY bl.id DESC", (user["id"],))
    return q(sql + "ORDER BY bl.id DESC")


class PayIn(BaseModel):
    method: str = "UPI"


@app.post("/api/bills/{bid}/pay")
def pay(bid: int, b: PayIn, user=Depends(need("citizen"))):
    bl = q("SELECT bl.* FROM bills bl JOIN bookings k ON k.id=bl.booking_id WHERE bl.id=? AND k.user_id=?",
           (bid, user["id"]), one=True)
    if not bl:
        raise HTTPException(404, "Bill not found")
    if bl["paid"]:
        raise HTTPException(400, "Already paid")
    # Demo payment. To go live, create a Razorpay/Stripe order here and mark paid on webhook.
    q("UPDATE bills SET paid=1, method=?, paid_at=? WHERE id=?", (b.method, now(), bid), commit=True)
    return {"ok": True}


@app.get("/bill/{bid}", response_class=HTMLResponse)
def bill_page(bid: int, token: str):
    u = user_from_token(token)
    r = q(
        "SELECT bl.*, b.report_id, b.slot, b.user_id, b.plumber_id, b.notes, c.name AS cname, c.phone AS cphone, "
        "p.name AS pname, p.phone AS pphone, rp.category, rp.description FROM bills bl "
        "JOIN bookings b ON b.id=bl.booking_id JOIN users c ON c.id=b.user_id JOIN users p ON p.id=b.plumber_id "
        "JOIN reports rp ON rp.id=b.report_id WHERE bl.id=?", (bid,), one=True)
    if not r:
        raise HTTPException(404, "Bill not found")
    if u["role"] in ("citizen", "plumber") and u["id"] not in (r["user_id"], r["plumber_id"]):
        raise HTTPException(403, "Not your bill")
    esc = lambda s: str(s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    paid = f"PAID via {esc(r['method'])} on {esc(r['paid_at'])}" if r["paid"] else "UNPAID"
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Bill #{bid}</title>
<style>body{{font-family:Arial;max-width:640px;margin:30px auto;padding:0 16px;color:#222}}
table{{width:100%;border-collapse:collapse;margin:16px 0}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}
.r{{text-align:right}}.tot td{{font-weight:bold;font-size:18px}}.badge{{display:inline-block;padding:4px 10px;border-radius:6px;
background:{'#d4edda' if r['paid'] else '#f8d7da'}}}button{{padding:8px 14px}}@media print{{button{{display:none}}}}</style></head><body>
<h1>AquaTrack Service Bill</h1><p>Bill #{bid} &middot; Report #{r['report_id']} &middot; {esc(r['created'])}</p>
<p><b>Customer:</b> {esc(r['cname'])} ({esc(r['cphone'])})<br><b>Plumber:</b> {esc(r['pname'])} ({esc(r['pphone'])})<br>
<b>Visit slot:</b> {esc(r['slot']).replace('T',' ')}<br><b>Issue:</b> {esc(r['category'])} &ndash; {esc(r['description'])}<br>
<b>Work notes:</b> {esc(r['notes'])}</p>
<table><tr><th>Item</th><th class="r">Amount (&#8377;)</th></tr>
<tr><td>Labour</td><td class="r">{r['labour']:.2f}</td></tr><tr><td>Materials</td><td class="r">{r['materials']:.2f}</td></tr>
<tr><td>GST (18%)</td><td class="r">{r['gst']:.2f}</td></tr><tr class="tot"><td>Total</td><td class="r">{r['total']:.2f}</td></tr></table>
<p class="badge">{paid}</p><p><button onclick="window.print()">Print / Save as PDF</button></p></body></html>"""


# ----------------------------------------------------------------- admin / authority
@app.get("/api/stats")
def stats(user=Depends(need("authority", "admin"))):
    reps = q("SELECT category,status,lat,lon,dup_count FROM reports WHERE duplicate_of IS NULL")
    by_status = {s: 0 for s in STATUSES}
    by_cat = {c: 0 for c in CATEGORIES}
    grid = {}
    for r in reps:
        by_status[r["status"]] += 1
        by_cat[r["category"]] += 1
        key = (round(r["lat"], 2), round(r["lon"], 2))
        grid[key] = grid.get(key, 0) + 1 + r["dup_count"]
    hotspots = [{"lat": k[0], "lon": k[1], "count": v} for k, v in sorted(grid.items(), key=lambda x: -x[1])[:5]]
    money = q("SELECT COALESCE(SUM(total),0) AS billed, COALESCE(SUM(CASE WHEN paid=1 THEN total END),0) AS collected FROM bills", one=True)
    return {
        "total": len(reps), "merged_duplicates": sum(r["dup_count"] for r in reps),
        "by_status": by_status, "by_category": by_cat, "hotspots": hotspots,
        "plumbers": q("SELECT COUNT(*) AS n FROM users WHERE role='plumber'", one=True)["n"],
        "jobs_done": q("SELECT COUNT(*) AS n FROM bookings WHERE status='Completed'", one=True)["n"],
        "billed": money["billed"], "collected": money["collected"],
    }


@app.get("/api/users")
def users(user=Depends(need("admin"))):
    return q("SELECT id,name,email,phone,role,area,created FROM users ORDER BY id")


class AdminUserIn(BaseModel):
    name: str
    email: str
    password: str
    role: str


@app.post("/api/users")
def create_user(b: AdminUserIn, user=Depends(need("admin"))):
    if b.role not in ("admin", "authority"):
        raise HTTPException(400, "Role must be admin or authority")
    if q("SELECT id FROM users WHERE email=?", (b.email.lower().strip(),), one=True):
        raise HTTPException(400, "Email already registered")
    return {"id": add_user(b.name, b.email, b.password, b.role)}


@app.get("/api/export.csv")
def export_csv(token: str):
    u = user_from_token(token)
    if u["role"] not in ("admin", "authority"):
        raise HTTPException(403, "Not allowed")
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "category", "status", "description", "lat", "lon", "duplicates_merged", "created"])
    for r in q("SELECT * FROM reports WHERE duplicate_of IS NULL ORDER BY id"):
        w.writerow([r["id"], r["category"], r["status"], r["description"], r["lat"], r["lon"], r["dup_count"], r["created"]])
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=aquatrack_reports.csv"})


# ----------------------------------------------------------------- frontend
@app.get("/")
def index():
    return FileResponse(os.path.join(BASE, "static", "index.html"))


app.mount("/uploads", StaticFiles(directory=UPLOADS), name="uploads")
