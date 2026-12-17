"""J.A.R.V.I.S. - Biomedical Engineering AI Companion (Streamlit + Gemini)."""
import hashlib, io, json, os, re, sqlite3
from datetime import date, datetime

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from PIL import Image
from pypdf import PdfReader
from scipy import signal

load_dotenv()
st.set_page_config(page_title="J.A.R.V.I.S.", page_icon="🫀", layout="wide")
st.markdown("""<style>
[data-testid="stSidebar"]{background:#0a1f3c}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] span{color:#e6f0fb}
[data-testid="stSidebar"] button p{color:#0a1f3c}
h1,h2,h3{color:#2b7bd0}
.stButton button{border-radius:6px;border:1px solid #2b7bd0}
</style>""", unsafe_allow_html=True)

LOGO = """<svg xmlns="http://www.w3.org/2000/svg" width="260" height="60" viewBox="0 0 260 60">
<path d="M0 34h30l8-12 8 26 10-42 10 40 7-12h25" fill="none" stroke="#35c3e8" stroke-width="3"/>
<text x="104" y="40" font-family="Arial" font-size="24" font-weight="bold" fill="#fff">J.A.R.V.I.S.</text></svg>"""

SYSTEM = """You are J.A.R.V.I.S., a biomedical engineering assistant for students, engineers and technicians.
Reply in the user's language (English, Tamil or Tanglish). Use Markdown, LaTeX, tables and code blocks.
Never invent readings, model numbers, error codes, tolerances, standards clauses or citations.
No definitive diagnosis or treatment advice. Never suggest bypassing alarms or interlocks.
Say what needs verification with manuals, current official standards or qualified professionals."""

for k, v in {"chat": [], "doc_chat": [], "cal": [], "lib": {}}.items():
    st.session_state.setdefault(k, v)


# ---------- AI helpers ----------
def api_key():
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY")


@st.cache_resource
def get_client(key):
    return genai.Client(api_key=key)


def part(data, mime):
    return types.Part.from_bytes(data=data, mime_type=mime)


def stream(contents):
    """Yield Gemini response text; show readable errors, never fake answers."""
    if not api_key():
        st.error("GEMINI_API_KEY illa. .env file-la add pannunga.")
        return
    try:
        cfg = types.GenerateContentConfig(system_instruction=SYSTEM,
                                          max_output_tokens=st.session_state.get("max_tok", 4096))
        for chunk in get_client(api_key()).models.generate_content_stream(
                model=st.session_state.get("model") or "gemini-3.8-flash", contents=contents, config=cfg):
            yield chunk.text or ""
    except errors.APIError as e:
        st.error({429: "Free quota mudinjiduchu. Konjam neram kazhichu try pannunga.",
                  404: "Model support aagala. Settings-la model maathunga.",
                  401: "API key invalid.", 403: "API key-ku permission illa."}.get(e.code, f"Gemini error {e.code}: check key/model/file."))
    except Exception:
        st.error("Network or connection error. Internet check pannunga.")


def ask(contents):
    return st.write_stream(stream(contents))


def image_bytes(file):
    """Compress an image before sending it, to save quota."""
    img = Image.open(file).convert("RGB")
    img.thumbnail((1280, 1280))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def speak(text):
    """Browser text-to-speech (free). Voices depend on the device."""
    clean = re.sub(r"[*#`|$_>]", "", text)[:1500]
    lang = "ta-IN" if re.search(r"[\u0B80-\u0BFF]", clean) else "en-IN"
    js = json.dumps(clean).replace("<", "\\u003c")
    components.html(f"""<button onclick='speechSynthesis.cancel();let u=new SpeechSynthesisUtterance({js});
u.lang="{lang}";speechSynthesis.speak(u)'>Play voice</button>
<button onclick='speechSynthesis.cancel()'>Stop</button>""", height=40)


# ---------- Pages ----------
def home():
    st.title("J.A.R.V.I.S.")
    st.write("Just Another Rather Very Intelligent System: your intelligent biomedical engineering companion.")
    n = db("SELECT COUNT(*) n FROM assets").n[0]
    a, b, c = st.columns(3)
    a.metric("AI status", "Key loaded" if api_key() else "Key missing")
    b.metric("Assets", int(n))
    c.metric("Calibration records", len(st.session_state.cal))
    st.info("Sidebar-la module select pannunga. Camera and mic-ku browser permission kekkum. Educational use only.")


def chat():
    st.header("AI chat assistant")
    s = st.session_state
    if st.button("New chat / clear"):
        s.chat = []
    for m in s.chat:
        st.chat_message(m["role"]).markdown(m["text"])
    quick = None
    if not s.chat:
        for col, q in zip(st.columns(3), ["Explain ECG lead system", "Ventilator working principle", "ESP32 pulse oximeter project"]):
            if col.button(q):
                quick = q
    voice = st.audio_input("Voice question (record, then stop)")
    msg = st.chat_input("Ask anything about BME", accept_file="multiple", file_type=["png", "jpg", "jpeg", "pdf"])
    text, files = quick, []
    if msg:
        text, files = msg.text or "Explain the attachment.", msg.files
    elif voice:
        h = hashlib.md5(voice.getvalue()).hexdigest()
        if h != s.get("last_voice"):
            s.last_voice, text, files = h, "Answer the question in this audio.", [voice]
    if text:
        parts = []
        for f in files:
            if f.size > 10_000_000:
                st.warning(f"{f.name}: 10 MB limit.")
                continue
            parts.append(part(f.getvalue(), f.type or "audio/wav"))
        st.chat_message("user").markdown(text)
        history = [types.Content(role="user" if m["role"] == "user" else "model",
                                 parts=m.get("parts", []) + [types.Part.from_text(text=m["text"])]) for m in s.chat[-10:]]
        history.append(types.Content(role="user", parts=parts + [types.Part.from_text(text=text)]))
        with st.chat_message("assistant"):
            answer = ask(history)
        if answer:
            s.chat += [{"role": "user", "text": text, "parts": parts}, {"role": "assistant", "text": answer}]
    if s.chat and st.toggle("Voice reply"):
        speak(s.chat[-1]["text"])


def vision():
    st.header("J.A.R.V.I.S. Vision")
    mode = st.radio("Source", ["Upload", "Camera"], horizontal=True)
    if mode == "Upload":
        f = st.file_uploader("Drag and drop an image", ["png", "jpg", "jpeg", "webp"])
    else:
        st.caption("Manual capture mode (continuous live analysis illa).")
        f = st.camera_input("Capture")
    if not f:
        return
    data = image_bytes(f)
    st.image(data, width=420)
    kind = st.selectbox("Analysis", ["Equipment identification", "Medical image/waveform (educational)"])
    q = st.text_input("Follow-up question (optional)")
    if st.button("Analyze"):
        if kind.startswith("Equipment"):
            prompt = """Identify from visible evidence only: name; confidence High/Medium/Low; visual evidence; alternatives;
manufacturer/model only if readable; working principle; major components; applications; visible observations;
safety checks. If unclear ask for a better image. Do not infer internal faults."""
        else:
            prompt = "Give preliminary educational observations only. No diagnosis, no invented measurements. Advise professional review."
        st.session_state.vision = ask([part(data, "image/jpeg"), prompt + "\n" + q])
    elif st.session_state.get("vision"):
        st.markdown(st.session_state.vision)
    if st.session_state.get("vision"):
        speak(st.session_state.vision)


EQUIP = {"Diagnostic": ["ECG machine", "EEG machine", "EMG machine", "Ultrasound", "X-ray", "CT scanner", "MRI", "Pulse oximeter", "BP monitor"],
         "Therapeutic": ["Defibrillator", "Ventilator", "Syringe pump", "Infusion pump", "Anesthesia machine", "Dialysis machine", "Electrosurgical unit"],
         "Monitoring and lab": ["Patient monitor", "Centrifuge", "Incubator", "Autoclave"]}


def library():
    st.header("Medical equipment library")
    cat = st.selectbox("Category", ["All"] + list(EQUIP))
    q = st.text_input("Search").lower()
    items = [e for c, l in EQUIP.items() if cat in ("All", c) for e in l if q in e.lower()]
    if not items:
        return st.info("No match.")
    e = st.selectbox("Equipment", items)
    st.caption("AI-generated explanation, not verified reference material.")
    if st.button("Show details"):
        out = ask(f"For {e}: category, working principle, components, clinical applications, common faults, maintenance, calibration, safety.")
        if out:
            st.session_state.lib[e] = out
    elif e in st.session_state.lib:
        st.markdown(st.session_state.lib[e])


def troubleshoot():
    st.header("Equipment troubleshooting")
    info = {k: st.text_input(k) for k in ["Equipment", "Manufacturer", "Model", "Error code"]}
    sym = st.text_area("Symptoms")
    img = st.file_uploader("Equipment image", ["png", "jpg", "jpeg"])
    man = st.file_uploader("Manual (PDF, max 10 MB)", ["pdf"])
    if st.button("Troubleshoot"):
        if not info["Equipment"] or not sym:
            return st.warning("Equipment and symptoms venum.")
        parts = [part(image_bytes(img), "image/jpeg")] if img else []
        if man and man.size <= 10_000_000:
            parts.append(part(man.getvalue(), "application/pdf"))
        ask(parts + [f"{info} Symptoms: {sym}. Give causes, explanation, safe steps, test instruments, preventive maintenance, "
                     "escalation. Put electrical and patient safety first. Do not guess error code meanings."])


def calibration():
    st.header("Calibration assistant")
    eq = st.selectbox("Equipment", ["ECG machine", "Defibrillator", "Ventilator", "Patient monitor", "Syringe pump",
                                    "Infusion pump", "BP monitor", "Pulse oximeter", "Temperature sensor"])
    if st.button("Guidance"):
        ask(f"Calibration principle, reference instruments and procedure for {eq}. Do not state tolerances as official.")
    param = st.text_input("Parameter and unit")
    ref = st.number_input("Reference value", value=0.0)
    meas = st.number_input("Measured value", value=0.0)
    tol = st.number_input("Acceptance tolerance (± %), from manual/SOP", min_value=0.0)
    if st.button("Calculate and record"):
        if ref == 0 or tol == 0:
            st.error("Reference and tolerance zero-va irukka koodadhu.")
        else:
            err = meas - ref
            pct = err / abs(ref) * 100
            res = "PASS" if abs(pct) <= tol + 1e-9 else "FAIL"
            st.write(f"Absolute error {abs(err):.4g}, percentage error {pct:.3f}%: **{res}**")
            st.session_state.cal.append(dict(time=datetime.now().isoformat(timespec="seconds"), equipment=eq, parameter=param,
                                             reference=ref, measured=meas, error=err, percent=pct, tolerance=tol, result=res))
    if st.session_state.cal:
        df = pd.DataFrame(st.session_state.cal)
        st.dataframe(df)
        st.download_button("Download records", df.to_csv(index=False), "calibration.csv")


# name: (inputs, formula, function, unit)
CALC = {
    "Heart rate": (["RR interval (s)"], "60/RR", lambda r: 60 / r, "bpm"),
    "Respiratory rate": (["Breaths", "Time (s)"], "breaths×60/time", lambda b, t: b * 60 / t, "breaths/min"),
    "BMI": (["Weight (kg)", "Height (m)"], "kg/m²", lambda w, h: w / h**2, "kg/m²"),
    "Mean arterial pressure": (["Systolic (mmHg)", "Diastolic (mmHg)"], "(SBP+2·DBP)/3", lambda s, d: (s + 2*d) / 3, "mmHg"),
    "Cardiac output": (["HR (bpm)", "Stroke volume (mL)"], "HR×SV/1000", lambda h, s: h * s / 1000, "L/min"),
    "Stroke volume": (["EDV (mL)", "ESV (mL)"], "EDV−ESV", lambda a, b: a - b, "mL"),
    "Infusion flow rate": (["Volume (mL)", "Time (h)"], "V/t", lambda v, t: v / t, "mL/h"),
    "Resistance": (["Voltage (V)", "Current (A)"], "V/I", lambda v, i: v / i, "Ω"),
    "Power": (["Voltage (V)", "Current (A)"], "V×I", lambda v, i: v * i, "W"),
    "Amplifier gain": (["Vin (V)", "Vout (V)"], "20·log10|Vout/Vin|", lambda i, o: 20*np.log10(abs(o / i)), "dB"),
    "RC cutoff frequency": (["R (Ω)", "C (µF)"], "1/(2πRC)", lambda r, c: 1 / (2*np.pi*r*c*1e-6), "Hz"),
    "Sensor sensitivity": (["Change in output", "Change in input"], "ΔOut/ΔIn", lambda o, i: o / i, "output/input"),
    "Percentage error": (["True value", "Measured"], "(M−T)/T×100", lambda t, m: (m - t) / t * 100, "%"),
    "Battery life": (["Capacity (mAh)", "Load (mA)"], "C/I (ideal)", lambda c, i: c / i, "h"),
    "Sampling frequency": (["Samples", "Duration (s)"], "N/T", lambda n, t: n / t, "Hz"),
    "mmHg to kPa": (["mmHg"], "mmHg×0.133322", lambda x: x * 0.133322, "kPa"),
    "Celsius to Fahrenheit": (["°C"], "°C×9/5+32", lambda x: x * 9 / 5 + 32, "°F"),
}


def calculators():
    st.header("Biomedical calculators")
    st.caption("Educational tools, not clinical recommendations.")
    name = st.selectbox("Calculator", list(CALC))
    labels, formula, fn, unit = CALC[name]
    vals = [st.number_input(x, value=None, format="%.6f", key=name + x) for x in labels]
    st.write("Formula:", formula)
    if st.button("Calculate"):
        if None in vals or (name != "Celsius to Fahrenheit" and min(vals) < 0):
            return st.error("Valid (non-negative) values kudunga.")
        try:
            result = fn(*map(np.float64, vals))
            if not np.isfinite(result):
                raise ZeroDivisionError
            st.write("Substitution:", ", ".join(f"{k} = {v:g}" for k, v in zip(labels, vals)))
            st.success(f"{name}: {result:.4g} {unit}")
        except (ZeroDivisionError, FloatingPointError):
            st.error("Zero division / invalid input.")


def analyzer():
    st.header("Biomedical signal analyzer")
    kind = st.selectbox("Signal", ["ECG", "EEG", "EMG", "PPG", "Respiratory"])
    fs = st.number_input("Sampling frequency (Hz)", 1.0, 100000.0, 250.0)
    f = st.file_uploader("CSV upload", ["csv"])
    try:
        if f:
            df = pd.read_csv(f).select_dtypes("number")
            x = df[st.selectbox("Column", df.columns)].dropna().to_numpy(float)
        elif st.checkbox("Use SYNTHETIC demo signal (not patient data)"):
            t = np.arange(0, 10, 1 / fs)
            noise = 0.1 * np.random.default_rng(0).standard_normal(t.size)
            x = {"ECG": np.exp(-((t % 0.8 - 0.4) / 0.02) ** 2), "EEG": np.sin(2*np.pi*10*t),
                 "EMG": noise * 8 * (np.sin(2*np.pi*0.3*t) > 0), "PPG": np.sin(2*np.pi*1.2*t) + .3*np.sin(2*np.pi*2.4*t),
                 "Respiratory": np.sin(2*np.pi*0.25*t)}[kind] + noise
        else:
            return
        ftype = st.selectbox("Filter", ["None", "lowpass", "highpass", "bandpass"])
        lo = st.number_input("Low / single cutoff (Hz)", 0.01, value=0.5)
        hi = st.number_input("High cutoff (Hz, bandpass)", 0.01, value=40.0)
        notch = st.selectbox("Notch (Hz)", [0, 50, 60])
        y = x.copy()
        if ftype != "None":
            cut = [lo, hi] if ftype == "bandpass" else lo
            y = signal.sosfiltfilt(signal.butter(4, cut, ftype, fs=fs, output="sos"), y)
        if notch:
            y = signal.filtfilt(*signal.iirnotch(notch, 30, fs), y)
    except Exception as e:
        return st.error(f"Data / filter settings check pannunga (cutoff < fs/2): {e}")
    if y.size < 2:
        return st.error("Too few samples.")
    t = np.arange(y.size) / fs
    peaks, _ = signal.find_peaks(y, distance=max(1, int(fs * 0.3)), prominence=np.std(y))
    fig = px.line(x=t, y=y, labels={"x": "Time (s)", "y": "Amplitude"})
    fig.add_scatter(x=t[peaks], y=y[peaks], mode="markers", name="Peaks")
    st.plotly_chart(fig)
    st.plotly_chart(px.line(x=np.fft.rfftfreq(y.size, 1 / fs), y=np.abs(np.fft.rfft(y - y.mean())) / y.size,
                            labels={"x": "Frequency (Hz)", "y": "Magnitude"}))
    st.write(dict(mean=float(y.mean()), std=float(y.std()), min=float(y.min()), max=float(y.max()),
                  rms=float(np.sqrt(np.mean(y**2))), peaks=int(peaks.size)))
    st.download_button("Download processed CSV", pd.DataFrame({"time": t, "raw": x, "processed": y}).to_csv(index=False), "signal.csv")
    lang = st.radio("Generate code", ["Python", "MATLAB"], horizontal=True)
    if st.button("Generate"):
        ask(f"{lang} code to load signal.csv (columns time, raw, processed), fs={fs} Hz, {ftype} filter {lo}-{hi} Hz, "
            f"notch {notch} Hz, FFT and peak detection for {kind}.")


@st.cache_data(show_spinner="Reading PDF...")
def pdf_chunks(data):
    chunks = []
    for n, page in enumerate(PdfReader(io.BytesIO(data)).pages, 1):
        text = page.extract_text() or ""
        chunks += [(n, text[i:i + 1500]) for i in range(0, len(text), 1300)]
    return chunks


def documents():
    st.header("Document intelligence")
    f = st.file_uploader("PDF (max 20 MB)", ["pdf"])
    if not f:
        return
    if f.size > 20_000_000:
        return st.error("File too large.")
    try:
        chunks = pdf_chunks(f.getvalue())
    except Exception:
        return st.error("PDF read panna mudiyala (encrypted/corrupt).")
    if not any(c.strip() for _, c in chunks):
        return st.warning("Scanned PDF: text illa, OCR venum.")
    s = st.session_state
    if s.get("doc_id") != f.file_id:
        s.doc_id, s.doc_chat = f.file_id, []
    for q_, a_ in s.doc_chat:
        st.chat_message("user").write(q_)
        st.chat_message("assistant").write(a_)
    summ = st.button("Summarize")
    q = st.chat_input("Ask about this document")
    if summ or q:
        if q:
            words = set(re.findall(r"\w{3,}", q.lower()))
            top = sorted(chunks, key=lambda c: -sum(c[1].lower().count(w) for w in words))[:8]
        else:
            top = chunks[::max(1, len(chunks) // 20)][:20]
            st.caption("Large documents: summary uses sampled sections.")
        context = "\n".join(f"[Page {p}] {c}" for p, c in top)
        ans = ask(f"Use only this text and cite [Page n]. Say if not found.\nPrevious: {s.doc_chat[-3:]}\n{context}\n\nTask: {q or 'Summarize'}")
        if q and ans:
            s.doc_chat.append((q, ans))


def learning():
    st.header("BME learning hub")
    subject = st.text_input("Subject / topic", "Biomedical instrumentation")
    mode = st.selectbox("Need", ["Beginner explanation", "Advanced explanation", "2-mark answer", "5-mark answer", "8-mark answer",
                                 "10-mark answer", "13-mark answer", "15-mark answer", "Study notes", "GATE BM practice",
                                 "Viva questions", "Flashcards", "Block diagram (text)", "Project ideas", "MATLAB program",
                                 "Python program", "Arduino program", "Research guidance", "Interactive quiz"])
    if mode != "Interactive quiz":
        if st.button("Generate"):
            ask(f"{mode} on {subject}.")
        return
    if st.button("New quiz"):
        raw = "".join(stream(f'5 MCQs on {subject}. Return only a JSON list: [{{"q":"","options":["","","",""],"answer":0,"why":""}}]'))
        try:
            st.session_state.quiz = json.loads(raw[raw.index("["):raw.rindex("]") + 1])
        except ValueError:
            st.error("Quiz generate aagala, marubadiyum try pannunga.")
    for i, x in enumerate(st.session_state.get("quiz", [])):
        pick = st.radio(x["q"], x["options"], index=None, key=f"q{i}{x['q']}")
        if pick:
            right = x["options"][x["answer"]]
            (st.success if pick == right else st.error)(f"Answer: {right}. {x['why']}")


def db(sql, args=()):
    con = sqlite3.connect("jarvis_assets.db")
    try:
        with con:
            con.execute("CREATE TABLE IF NOT EXISTS assets(asset_id TEXT PRIMARY KEY,name TEXT,manufacturer TEXT,model TEXT,"
                        "serial TEXT,installed TEXT,location TEXT,next_pm TEXT,next_calibration TEXT,status TEXT)")
            con.execute("CREATE TABLE IF NOT EXISTS service(asset_id TEXT,service_date TEXT,record TEXT)")
            if sql.startswith("SELECT"):
                return pd.read_sql_query(sql, con, params=args)
            con.execute(sql, args)
    finally:
        con.close()


def maintenance():
    st.header("Maintenance management")
    st.caption("Equipment records only. Patient data podaadheenga.")
    with st.form("asset"):
        v = [st.text_input(x) for x in ["Asset ID", "Equipment name", "Manufacturer", "Model number", "Serial number"]]
        d1 = st.date_input("Installation date", date.today())
        loc = st.text_input("Location")
        d2 = st.date_input("Next preventive maintenance", date.today())
        d3 = st.date_input("Next calibration", date.today())
        status = st.selectbox("Status", ["In service", "Under repair", "Out of service"])
        if st.form_submit_button("Save / update"):
            if v[0] and v[1]:
                db("INSERT OR REPLACE INTO assets VALUES(?,?,?,?,?,?,?,?,?,?)", (*v, str(d1), loc, str(d2), str(d3), status))
                st.success("Saved.")
            else:
                st.error("Asset ID and name venum.")
    assets = db("SELECT * FROM assets")
    st.dataframe(assets)
    st.download_button("Asset report", assets.to_csv(index=False), "assets.csv")
    if len(assets):
        aid = st.selectbox("Service record for", assets.asset_id)
        note = st.text_input("Work done")
        if st.button("Add record") and note:
            db("INSERT INTO service VALUES(?,?,?)", (aid, str(date.today()), note))
        hist = db("SELECT * FROM service WHERE asset_id=?", (aid,))
        st.dataframe(hist)
        st.download_button("History report", hist.to_csv(index=False), "history.csv")


def qara():
    st.header("QA/RA assistant")
    st.warning("Educational only. Current official standards-oda verify pannunga.")
    topic = st.selectbox("Topic", ["ISO 13485", "ISO 14971", "IEC 60601", "IEC 62304", "ISO/IEC 17025", "NABL", "Risk management",
                                   "CAPA", "SOP", "QMS", "Device classification", "Indian MDR 2017", "FDA", "EU MDR"])
    kind = st.radio("Output", ["Explanation", "Checklist", "Template"], horizontal=True)
    q = st.text_input("Specific question (optional)")
    if st.button("Generate"):
        ask(f"{kind} on {topic}. {q} Flag points needing verification.")


def settings():
    st.header("Settings")
    opts = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    cur = st.session_state.get("model") or os.getenv("GEMINI_MODEL") or opts[0]
    st.session_state.model = st.text_input("Gemini model (" + ", ".join(opts) + ")", cur)
    st.session_state.max_tok = st.slider("Max output tokens", 512, 8192, st.session_state.get("max_tok", 4096), 256)
    st.write("API key:", "configured" if api_key() else "missing")
    st.write("Light/Dark theme: top-right menu (⋮) > Settings.")


PAGES = {"Home dashboard": home, "AI chat assistant": chat, "J.A.R.V.I.S. Vision": vision, "Equipment library": library,
         "Troubleshooting": troubleshoot, "Calibration assistant": calibration, "Calculators": calculators,
         "Signal analyzer": analyzer, "Document intelligence": documents, "BME learning hub": learning,
         "Maintenance": maintenance, "QA/RA assistant": qara, "Settings": settings}

st.session_state.setdefault("model", os.getenv("GEMINI_MODEL", "gemini-3.8-flash"))
st.sidebar.image(LOGO)
PAGES[st.sidebar.radio("Modules", list(PAGES))]()
