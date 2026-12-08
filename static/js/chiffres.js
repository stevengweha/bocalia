const pad = document.getElementById("pad");
const ctx = pad.getContext("2d");
const guessBtn = document.getElementById("guess");
const clearBtn = document.getElementById("clear");
const empty = document.getElementById("empty");
const out = document.getElementById("out");
const errBox = document.getElementById("err");
const nameEl = document.getElementById("name");
const bar = document.getElementById("bar");
const conf = document.getElementById("conf");
const digitsList = document.getElementById("digits");

const LINE_WIDTH = 22;   // largeur du trait de dessin, en pixels dans le repère interne du canvas
let drawing = false, last = null, dirty = false;

function resetPad() {
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, pad.width, pad.height);
  ctx.strokeStyle = "#fff";
  ctx.fillStyle = "#fff";
  ctx.lineWidth = LINE_WIDTH;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
}
resetPad();

// Coordonnées dans le repère interne du canvas, quelle que soit sa taille à l'écran
function pos(e) {
  const r = pad.getBoundingClientRect();
  return {
    x: (e.clientX - r.left) * pad.width / r.width,
    y: (e.clientY - r.top) * pad.height / r.height,
  };
}

// Pointer events = souris + doigt + stylet
pad.addEventListener("pointerdown", e => {
  e.preventDefault();
  pad.setPointerCapture(e.pointerId);
  drawing = true;
  last = pos(e);
  ctx.beginPath();
  ctx.arc(last.x, last.y, LINE_WIDTH / 2, 0, Math.PI * 2);
  ctx.fill();
  dirty = true;
});

pad.addEventListener("pointermove", e => {
  if (!drawing) return;
  const p = pos(e);
  ctx.beginPath();
  ctx.moveTo(last.x, last.y);
  ctx.lineTo(p.x, p.y);
  ctx.stroke();
  last = p;
});

const stop = () => { drawing = false; };
pad.addEventListener("pointerup", stop);
pad.addEventListener("pointercancel", stop);

clearBtn.onclick = () => {
  resetPad();
  dirty = false;
  out.hidden = true;
  errBox.hidden = true;
  empty.hidden = false;
};

guessBtn.onclick = () => {
  if (!dirty) return showError("Dessinez d’abord un chiffre.");
  guessBtn.disabled = true;
  pad.toBlob(async blob => {
    try {
      const fd = new FormData();
      fd.append("file", blob, "dessin.png");
      const res = await fetch("/predict-digit/", { method: "POST", body: fd });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || `Erreur serveur (${res.status})`);
      show(data);
    } catch (err) {
      showError(err.message);
    } finally {
      guessBtn.disabled = false;
    }
  }, "image/png");
};

function show(data) {
  const pct = Math.round(data.confidence * 100);
  nameEl.textContent = data.prediction;
  bar.style.width = pct + "%";
  conf.textContent = pct + " %";
  document.querySelector(".meter").setAttribute("aria-valuenow", pct);

  // Détail : un élément par chiffre détecté, de gauche à droite
  digitsList.innerHTML = "";
  (data.digits || []).forEach(d => {
    const dpct = Math.round(d.confidence * 100);
    const li = document.createElement("li");
    const n = document.createElement("span");
    n.textContent = `Chiffre ${d.position + 1} : ${d.label}`;
    const p = document.createElement("span");
    p.textContent = dpct + " %";
    const m = document.createElement("div");
    m.className = "meter";
    const b = document.createElement("span");
    b.style.width = dpct + "%";
    m.appendChild(b);
    li.append(n, p, m);
    digitsList.appendChild(li);
  });
  digitsList.hidden = !(data.digits && data.digits.length > 0);

  out.hidden = false;
  empty.hidden = true;
  errBox.hidden = true;
}

function showError(msg) {
  errBox.textContent = msg;
  errBox.hidden = false;
  out.hidden = true;
  empty.hidden = true;
}