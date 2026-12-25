import os, threading, time, urllib.request
import cv2, numpy as np, pygame, mediapipe as mp

# ---------- sound ----------
pygame.mixer.pre_init(44100, -16, 2, 256)
pygame.init()
pygame.mixer.set_num_channels(32)
DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sounds")
URL = "https://raw.githubusercontent.com/sonic-pi-net/sonic-pi/dev/etc/samples/"

def wav(src):
    os.makedirs(DIR, exist_ok=True)
    path = os.path.join(DIR, src + ".flac")
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL + src + ".flac", path + ".part")
        os.replace(path + ".part", path)
    a = pygame.sndarray.array(pygame.mixer.Sound(path))
    loud = np.abs(a.astype(np.int32)).max(axis=1)
    start = np.argmax(loud > 0.02 * loud.max())
    return pygame.sndarray.make_sound(a[max(0, start - 20):].copy())

SND = {n: (wav("drum_" + s + "_soft"), wav("drum_" + s + "_hard")) for n, s in
       (("SNARE", "snare"), ("HI TOM", "tom_hi"), ("MID TOM", "tom_mid"), ("FLOOR TOM", "tom_lo"))}
for n, s in (("CRASH", "drum_cymbal_hard"), ("RIDE", "ride_via"),
             ("HIHAT", "drum_cymbal_closed"), ("KICK", "drum_bass_hard")):
    SND[n] = (wav(s),) * 2

W, H = 1280, 720
# x, y, radius x, radius y, is cymbal
PADS = {"HI TOM": (495,290,120,64,0), "MID TOM": (775,290,125,66,0),
        "CRASH": (215,215,175,66,1), "RIDE": (1080,320,180,76,1),
        "FLOOR TOM": (975,500,165,95,0), "HIHAT": (165,440,140,60,1),
        "SNARE": (400,515,170,96,0), "KICK": (640,645,130,55,0)}
hit_t = {n: 0.0 for n in PADS}

def play(name, power=0.8):
    ch = SND[name][power > 0.65].play()
    if ch:
        ch.set_volume(0.35 + 0.65 * power)
    hit_t[name] = time.perf_counter()

def pt(p):
    return int(p[0]), int(p[1])

def unit(v):
    return v / (np.linalg.norm(v) + 1e-6)

def line(img, a, b, col, th=1):
    cv2.line(img, pt(a), pt(b), col, th, cv2.LINE_AA)

def label(img, s, org, size=0.5, col=(255,230,180)):
    cv2.putText(img, s, pt(org), cv2.FONT_HERSHEY_PLAIN, size * 2, col, 1, cv2.LINE_AA)

# ---------- wireframe kit ----------
def make_stage():
    img = np.full((H, W, 3), (22, 12, 6), np.uint8)
    for x in range(-1280, 2561, 160):
        line(img, (640 + (x - 640) * 0.15, 240), (x, H), (60, 40, 18))
    for i in range(12):
        y = 240 + 480 * (i / 11) ** 2
        line(img, (0, y), (W, y), (60, 40, 18))
    return img

def draw_kit(fx, now):
    for name, (cx, cy, rx, ry, cym) in PADS.items():
        age = now - hit_t[name]
        f = max(0, 1 - age / 0.3)
        base = (40,150,210) if cym else (190,140,30)
        col = tuple(int(b + (255 - b) * f) for b in base)
        if cym:
            cy += int(10 * np.exp(-4 * age) * np.sin(30 * age))
            line(fx, (cx, cy), (cx, 700), (90,70,40), 2)
        for k in (1, 0.75, 0.5, 0.25):
            cv2.ellipse(fx, (cx, cy), (int(rx*k), int(ry*k)), 0, 0, 360,
                        col, 2 if k == 1 else 1, cv2.LINE_AA)
        d = 0 if cym else int(ry * 0.7)
        if d:
            cv2.ellipse(fx, (cx, cy + d), (rx, ry), 0, 0, 180, col, 2, cv2.LINE_AA)
        for a in np.radians(range(0, 360, 30)):
            edge = (cx + rx*np.cos(a), cy + ry*np.sin(a))
            line(fx, (cx + rx*0.25*np.cos(a), cy + ry*0.25*np.sin(a)), edge, tuple(c//2 for c in col))
            if d and np.sin(a) >= 0:
                line(fx, edge, (edge[0], edge[1] + d), col)
            cv2.circle(fx, pt(edge), 3, col, -1, cv2.LINE_AA)
        if f:
            g = 1 + (1 - f) * 0.5
            cv2.ellipse(fx, (cx, cy), (int(rx*g), int(ry*g)), 0, 0, 360,
                        (255,120,255), max(1, int(6*f)), cv2.LINE_AA)
        label(fx, name, (cx - len(name)*6, cy + 6))

# ---------- stick finder: scans every angle around the hand ----------
ANG = np.radians(np.arange(0, 360, 4))
RAY = np.stack([np.cos(ANG), np.sin(ANG)], 1)
SIDE = np.stack([-np.sin(ANG), np.cos(ANG)], 1)[:, None]

def find_stick(img, grip, wrist, palm, prev):
    rad = np.linspace(0.8, 4.5, 48) * palm
    P = grip + RAY[:, None] * rad[None, :, None]
    def px(q):
        return img[np.clip(q[..., 1], 0, 479).astype(int), np.clip(q[..., 0], 0, 639).astype(int)]
    c = px(P)
    hit = np.zeros(P.shape[:2], bool)
    for w in (0.14, 0.27):
        a, b = c - px(P + SIDE*w*palm), c - px(P - SIDE*w*palm)
        hit |= (((a > 14) & (b > 14)) | ((a < -14) & (b < -14))).any(-1)
    hit &= ((P >= 0) & (P < [640, 480])).all(-1)
    gaps = np.lib.stride_tricks.sliding_window_view(~hit, 5, axis=1).all(-1)
    good = hit[:, :gaps.shape[1]] & (np.cumsum(gaps, 1) == 0)
    count = good.sum(1)
    last = np.where(good, np.arange(good.shape[1]), 0).max(1)
    ok = (rad[last] > 1.8*palm) & (count > 0.6*(last + 1)) & (RAY @ unit(wrist - grip) < 0.75)
    score = ok * count * (1 + 0.4*np.clip(RAY @ prev, 0, 1))
    i = int(score.argmax())
    return RAY[i] * rad[last[i]] if score[i] > 0 else None

# ---------- hands ----------
class Hand:
    def __init__(self, lm, now):
        self.rel, self.len, self.seen = 0.0, 2.5, 0.0
        self.anchor, self.tip, self.t = None, None, now
        self.vel, self.armed, self.last, self.trail = np.zeros(2), False, 0.0, []

    def update(self, lm, img, center, now):
        self.lm = lm
        grip = (lm[4] + lm[6]) / 2
        palm = max(np.linalg.norm(lm[9] - lm[0]), 20)
        axis = np.arctan2(*(lm[5] - lm[17])[::-1])
        guess = np.array([np.cos(axis + self.rel), np.sin(axis + self.rel)])
        v = find_stick(img, grip, lm[0], palm, guess)
        if v is not None:
            self.rel = np.arctan2(v[1], v[0]) - axis
            self.len = 0.5*self.len + 0.5*np.linalg.norm(v)/palm
            self.dir, self.seen = unit(v), now
        else:
            self.dir = guess
        self.cam_grip, self.cam_tip = grip, grip + self.dir*self.len*palm
        target = np.array([640, 600]) + (grip/[640, 480] - center) / [0.7, 0.55] * [W, H]
        if self.anchor is None:
            self.anchor = target
        k = min(1, 0.5 + np.linalg.norm(target - self.anchor)/60)
        self.anchor = self.anchor + k*(target - self.anchor)
        self.pts = self.anchor + (lm - grip) * (120/palm)
        tip = self.anchor + self.dir*self.len*100
        if self.tip is not None:
            self.vel = 0.35*self.vel + 0.65*(tip - self.tip)/max(now - self.t, 1e-3)
        self.tip, self.t = tip, now
        self.trail = [x for x in self.trail if now - x[1] < 0.15] + [(tip, now)]
        vy = self.vel[1]
        if vy < -90:
            self.armed = True
        elif self.armed and vy > 600 and now - self.last > 0.09:
            for p in (tip + self.vel*0.04, tip):
                d = {n: ((p[0]-c[0])/c[2])**2 + ((p[1]-c[1])/c[3])**2
                     for n, c in PADS.items() if n != "KICK"}
                n = min(d, key=d.get)
                if d[n] <= 1.3:
                    play(n, min(1, 0.35 + (vy - 600)/2200))
                    self.armed, self.last = False, now
                    break

# ---------- camera and legs ----------
class Camera:
    def __init__(self):
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        for p, v in ((cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")), (3, 640),
                     (4, 480), (cv2.CAP_PROP_FPS, 60), (cv2.CAP_PROP_BUFFERSIZE, 1)):
            self.cap.set(p, v)
        self.latest, self.running = (None, 0), True
        self.legs, self.lift = None, [0.0, 0.0]
        threading.Thread(target=self.read, daemon=True).start()
        threading.Thread(target=self.track_legs, daemon=True).start()

    def read(self):
        n = 0
        while self.running:
            ok, f = self.cap.read()
            if ok:
                n += 1
                self.latest = (cv2.resize(cv2.flip(f, 1), (640, 480)), n)
            else:
                time.sleep(0.01)

    def track_legs(self):
        pose = mp.solutions.pose.Pose(model_complexity=0, min_detection_confidence=0.5)
        state = [[None, None, 0.0], [None, None, 0.0]]   # joint, rest height, peak lift
        seen = 0
        while self.running:
            f, n = self.latest
            if f is None or n == seen:
                time.sleep(0.005)
                continue
            seen = n
            r = pose.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            if not r.pose_landmarks:
                self.legs = None
                continue
            L = r.pose_landmarks.landmark
            self.legs = {i: (L[i].x, L[i].y) for i in range(23, 29)
                         if L[i].visibility > 0.5 and L[i].y < 1}
            for side, s in enumerate(state):
                j = next((i for i in (25 + side, 27 + side) if i in self.legs), None)
                if j is None or j != s[0]:
                    s[:] = [j, self.legs[j][1] if j else None, 0.0]
                    self.lift[side] = 0.0
                    continue
                up = s[1] - self.legs[j][1]
                self.lift[side] = max(0, up)
                if up > max(0.035, s[2]):
                    s[2] = up
                elif s[2] and up < s[2]*0.6:       # foot coming down
                    play("KICK", min(1, 0.5 + s[2]*4))
                    s[1], s[2] = self.legs[j][1], 0.0
                elif not s[2]:
                    s[1] = 0.85*s[1] + 0.15*self.legs[j][1]

LEG_BONES = ((23,24), (23,25), (25,27), (24,26), (26,28))
BONES = mp.solutions.hands.HAND_CONNECTIONS

def draw_legs(img, legs, scale, off):
    q = {i: np.array(p)*scale + off for i, p in (legs or {}).items()}
    for a, b in LEG_BONES:
        if a in q and b in q:
            line(img, q[a], q[b], (255,80,200), 3)
    for p in q.values():
        cv2.circle(img, pt(p), 5, (255,255,255), -1)

def draw_hand(fx, h, now):
    for a, b in BONES:
        line(fx, h.pts[a], h.pts[b], (255,220,60), 3)
    for p in h.pts:
        cv2.circle(fx, pt(p), 6, (255,255,220), 1, cv2.LINE_AA)
    col = (90,255,120) if now - h.seen < 0.2 else (0,170,255)
    line(fx, h.anchor - h.dir*60, h.tip, col, 7)
    cv2.circle(fx, pt(h.tip), 16, col, 2, cv2.LINE_AA)
    for a, b in zip(h.trail, h.trail[1:]):
        line(fx, a[0], b[0], (255,150,60), 10)
    lo, hi = h.pts.min(0) - 18, h.pts.max(0) + 18
    for x, dx in ((lo[0], 24), (hi[0], -24)):
        for y, dy in ((lo[1], 24), (hi[1], -24)):
            line(fx, (x, y), (x + dx, y), col, 2)
            line(fx, (x, y), (x, y + dy), col, 2)
    label(fx, f"HAND  v={np.linalg.norm(h.vel):.0f}px/s", (lo[0], lo[1] - 8), col=col)

# ---------- main ----------
def main():
    cam, stage = Camera(), make_stage()
    tracker = mp.solutions.hands.Hands(max_num_hands=2, model_complexity=0,
                                       min_detection_confidence=0.5, min_tracking_confidence=0.5)
    cv2.namedWindow("Air Drums", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Air Drums", W, H)
    center, hands, view = np.array([0.5, 0.65]), [], stage
    seen, fps, last, full = 0, 0.0, time.perf_counter(), False
    while True:
        frame, n = cam.latest
        if frame is not None and n != seen:
            seen, now = n, time.perf_counter()
            fps, last = 0.9*fps + 0.1/max(now - last, 1e-3), now
            res = tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img = cv2.GaussianBlur(frame, (3, 3), 0).astype(np.int16)
            old, hands = [h for h in hands if now - h.t < 0.2], []
            for found in (res.multi_hand_landmarks or []):
                lm = np.array([[p.x*640, p.y*480] for p in found.landmark])
                h = min(old, key=lambda o: np.linalg.norm(o.lm[0] - lm[0]), default=None)
                if h and np.linalg.norm(h.lm[0] - lm[0]) < 220:
                    old.remove(h)
                else:
                    h = Hand(lm, now)
                h.update(lm, img, center, now)
                hands.append(h)

            fx = np.zeros_like(stage)
            draw_kit(fx, now)
            legs = cam.legs
            pip = (frame * 0.6).astype(np.uint8)
            draw_legs(pip, legs, (640, 480), (0, 0))
            draw_legs(fx, legs, (400, 300), (440, 440))
            for h in hands:
                draw_hand(fx, h, now)
                for a, b in BONES:
                    line(pip, h.lm[a], h.lm[b], (255,220,60), 2)
                if now - h.seen < 0.2:
                    line(pip, h.cam_grip, h.cam_tip, (90,255,120), 4)
            for i, x in enumerate((470, 800)):
                top = 700 - int(min(cam.lift[i]*1000, 110))
                cv2.rectangle(fx, (x, top), (x + 14, 700), (255,80,200), -1)
                label(fx, "LEG", (x - 10, 716), 0.45)

            glow = cv2.GaussianBlur(cv2.resize(fx, (320, 180)), (0, 0), 3)
            view = cv2.add(cv2.add(stage, fx), cv2.resize(glow, (W, H)))
            scan = int(now * 180) % H
            view[scan:scan+2] = cv2.add(view[scan:scan+2], (50, 35, 10, 0))
            view[50:245, 1005:1265] = cv2.resize(pip, (260, 195))
            cv2.rectangle(view, (1005, 50), (1265, 245), (255,200,40), 1)
            leg_text = "LEGS LOCKED" if legs and any(i > 24 for i in legs) else "LEGS NOT IN FRAME"
            label(view, f"AI DRUM VISION | {fps:.0f} FPS | HANDS {len(hands)} | {leg_text}", (20, 30), 0.6)
            label(view, "C center  SPACE kick  F fullscreen  Q quit", (20, H - 12), 0.45)

        cv2.imshow("Air Drums", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or cv2.getWindowProperty("Air Drums", cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" "):
            play("KICK")
        if key == ord("c") and hands:
            center = sum((h.lm[4] + h.lm[6])/2 for h in hands) / len(hands) / [640, 480]
        if key == ord("f"):
            full = not full
            cv2.setWindowProperty("Air Drums", cv2.WND_PROP_FULLSCREEN, int(full))
    cam.running = False
    time.sleep(0.2)
    cam.cap.release()
    cv2.destroyAllWindows()
    pygame.quit()

if __name__ == "__main__":
    main()