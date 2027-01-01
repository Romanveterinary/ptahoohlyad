const DISEASES = [
  {
    id: "coccidiosis",
    titleUk: "Кокцидіоз",
    color: "#ff9100",
    summary:
      "Паразитарне ураження кишечника (найчастіше Eimeria spp.). Часто проявляється у молодняку при вогкій підстилці.",
    signs: [
      "Слизовий, водянистий або кров’янистий послід (від оранжевого до темно-коричневого).",
      "Млявість, скуйовджене пір’я, зниження апетиту та приросту.",
      "Можливе зневоднення і блідість гребеня."
    ],
    actions: [
      "Ізолювати підозрілу птицю, перевірити стан підстилки (сухість, заміна).",
      "Відібрати проби посліду для лабораторного підтвердження (копрологія / ооцисти).",
      "Провести корекцію утримання, дезінфекцію та терапію за схемою ветлікаря."
    ]
  },
  {
    id: "healthy",
    titleUk: "Здорова",
    color: "#00e676",
    summary: "Зовнішній вигляд посліду відповідає нормі для здорової птиці.",
    signs: [
      "Сформована консистенція без домішок крові чи надлишку піни.",
      "Природний сіро-коричневий або оливковий колір із білою «шапочкою» уратів.",
      "Активна поведінка та стабільне споживання корму й води."
    ],
    actions: [
      "Продовжувати плановий контроль вентиляції, води й підстилки.",
      "Якщо в стаді є клінічні симптоми (чхання, млявість, падіж), не покладатися лише на фото — провести огляд."
    ]
  },
  {
    id: "newcastle",
    titleUk: "Хвороба Ньюкасла",
    color: "#ff5252",
    summary:
      "Висококонтагіозне вірусне захворювання птиці. Вимагає негайного реагування та підтвердження.",
    signs: [
      "Зеленкувато-жовтий або водянистий послід.",
      "Можливі респіраторні ознаки (хрипи, кашель, набряк навколо очей).",
      "Неврологічні симптоми (скручування шиї, паралічі), різке падіння несучості."
    ],
    actions: [
      "Негайно обмежити переміщення птиці, персоналу й інвентарю.",
      "Терміново повідомити держветслужбу та відібрати зразки для лабораторного дослідження (ПЛР/ІФА).",
      "Посилити біобезпеку та дезінфекцію приміщень."
    ]
  },
  {
    id: "salmonella",
    titleUk: "Сальмонельоз",
    color: "#ffc400",
    summary:
      "Бактеріальна інфекція, небезпечна також у контексті ветеринарно-санітарної безпеки продукції (зооантропоноз).",
    signs: [
      "Рідкий, пінистий, білувато-жовтий або зеленуватий послід.",
      "Забруднене пір’я навколо клоаки, пригнічення, спрага.",
      "У молодняку — скученість, втрата ваги, підвищена смертність."
    ],
    actions: [
      "Ізолювати підозрілу групу та відібрати матеріал для бактеріологічного посіву.",
      "Посилити контроль гігієни, питної води й корму; врахувати ризики для персоналу.",
      "Не застосовувати антибіотики навмання — орієнтуватися на чутливість та строки каренції."
    ]
  }
];

const MODEL_URL = "./models/densenet_model.onnx";
const INPUT_SIZE = 224;
const IMAGE_MEAN = 117.0;
const IMAGE_STD = 1.0;

let ortSession = null;

const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const homeView = document.getElementById("homeView");
const resultView = document.getElementById("resultView");
const refView = document.getElementById("refView");
const previewWrap = document.getElementById("previewWrap");
const previewImg = document.getElementById("previewImg");
const resultCard = document.getElementById("resultCard");
const topTitle = document.getElementById("topTitle");
const topPercent = document.getElementById("topPercent");
const barsContainer = document.getElementById("barsContainer");
const topDiseaseCard = document.getElementById("topDiseaseCard");
const refList = document.getElementById("refList");
const cameraInput = document.getElementById("cameraInput");
const galleryInput = document.getElementById("galleryInput");
const aboutModal = document.getElementById("aboutModal");

function setStatus(state, text) {
  statusDot.className = "dot" + (state === "ready" ? " ready" : state === "error" ? " error" : "");
  statusText.textContent = text;
}

function showView(view) {
  homeView.classList.toggle("hidden", view !== "home");
  resultView.classList.toggle("hidden", view !== "result");
  refView.classList.toggle("hidden", view !== "ref");
}

function renderDiseaseCard(d) {
  const card = document.createElement("div");
  card.className = "card disease-card";
  card.innerHTML = `
    <h3><span class="dot" style="background:${d.color}; width:10px; height:10px;"></span>${d.titleUk}</h3>
    <p>${d.summary}</p>
    <h4>На що звернути увагу:</h4>
    <ul>${d.signs.map((s) => `<li>${s}</li>`).join("")}</ul>
    <h4 style="color:${d.color};">Базові дії:</h4>
    <ul>${d.actions.map((a) => `<li>${a}</li>`).join("")}</ul>
  `;
  return card;
}

function populateReference() {
  refList.innerHTML = "";
  for (const d of DISEASES) {
    refList.appendChild(renderDiseaseCard(d));
  }
}

async function initModel() {
  if (ortSession) return ortSession;
  if (typeof ort === "undefined") {
    throw new Error("Не завантажено onnxruntime-web (потрібен інтернет при першому відкритті)");
  }
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  ort.env.wasm.numThreads = 1;
  setStatus("loading", "Завантаження моделі...");
  ortSession = await ort.InferenceSession.create(MODEL_URL, {
    executionProviders: ["wasm"]
  });
  setStatus("ready", "Модель готова (офлайн-кеш)");
  return ortSession;
}

function softmax(arr) {
  let maxVal = -Infinity;
  for (const v of arr) if (v > maxVal) maxVal = v;
  const exps = arr.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((v) => v / sum);
}

function normalizeScores(raw) {
  const vals = Array.from(raw);
  const sum = vals.reduce((a, b) => a + b, 0);
  const inRange = vals.every((v) => v >= -0.01 && v <= 1.01);
  if (inRange && sum >= 0.95 && sum <= 1.05) {
    return vals.map((v) => Math.max(0, Math.min(1, v)));
  }
  return softmax(vals);
}

async function analyzeImageFile(file) {
  if (!file) return;
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  previewWrap.classList.add("visible");
  resultCard.classList.add("hidden");
  topDiseaseCard.classList.add("hidden");
  showView("result");

  try {
    setStatus("loading", "Аналіз фото...");
    const session = await initModel();

    await new Promise((resolve, reject) => {
      if (previewImg.complete && previewImg.naturalWidth > 0) resolve();
      else {
        previewImg.onload = () => resolve();
        previewImg.onerror = () => reject(new Error("Не вдалося прочитати фото"));
      }
    });

    const canvas = document.createElement("canvas");
    canvas.width = INPUT_SIZE;
    canvas.height = INPUT_SIZE;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(previewImg, 0, 0, INPUT_SIZE, INPUT_SIZE);
    const imgData = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;

    // 1. Захисна перевірка якості кадру (відсікає темні/пересвічені/однотонні фото)
    let sumLuma = 0;
    let sumLumaSq = 0;
    const pixelCount = INPUT_SIZE * INPUT_SIZE;
    for (let i = 0; i < imgData.length; i += 4) {
      const luma = 0.299 * imgData[i] + 0.587 * imgData[i + 1] + 0.114 * imgData[i + 2];
      sumLuma += luma;
      sumLumaSq += luma * luma;
    }
    const meanLuma = sumLuma / pixelCount;
    const stdLuma = Math.sqrt(Math.max(0, sumLumaSq / pixelCount - meanLuma * meanLuma));

    if (meanLuma < 20 || meanLuma > 245 || stdLuma < 14) {
      const reason =
        meanLuma < 20
          ? "Фото занадто темне."
          : meanLuma > 245
            ? "Фото занадто засвічене."
            : "Кадр занадто однотонний — на фото не видно чіткого об'єкта.";
      topTitle.textContent = "Оцінку не проведено";
      topTitle.style.color = "#ff5252";
      topPercent.textContent = "—";
      barsContainer.innerHTML = `<p style="margin:6px 0 0; font-size:13px; color:#d2d7e0; line-height:1.45;">
        ${reason} Зробіть чітке фото <strong>саме посліду птиці</strong> крупним планом при хорошому освітленні.
      </p>`;
      resultCard.classList.remove("hidden");
      topDiseaseCard.classList.add("hidden");
      setStatus("error", "Фото відхилено");
      return;
    }

    const inputName = session.inputNames[0];
    const floatData = new Float32Array(INPUT_SIZE * INPUT_SIZE * 3);
    let outIdx = 0;
    for (let i = 0; i < imgData.length; i += 4) {
      floatData[outIdx++] = (imgData[i] - IMAGE_MEAN) / IMAGE_STD;
      floatData[outIdx++] = (imgData[i + 1] - IMAGE_MEAN) / IMAGE_STD;
      floatData[outIdx++] = (imgData[i + 2] - IMAGE_MEAN) / IMAGE_STD;
    }

    const inputTensor = new ort.Tensor("float32", floatData, [1, INPUT_SIZE, INPUT_SIZE, 3]);
    const outputs = await session.run({ [inputName]: inputTensor });
    const outName = session.outputNames[0];
    const probs = normalizeScores(outputs[outName].data);

    const ranked = DISEASES.map((disease, idx) => ({
      disease,
      prob: probs[idx] ?? 0
    })).sort((a, b) => b.prob - a.prob);

    const top = ranked[0];
    const second = ranked[1] || { prob: 0 };

    // 2. Захисний гейт впевненості та розриву (не проводити оцінку на сумнівних/сторонніх фото)
    if (top.prob < 0.72 || top.prob - second.prob < 0.25) {
      topTitle.textContent = "Оцінку не проведено";
      topTitle.style.color = "#ffc400";
      topPercent.textContent = "—";
      barsContainer.innerHTML = `<p style="margin:6px 0 0; font-size:13px; color:#d2d7e0; line-height:1.45;">
        На фото не вдалося впевнено розпізнати <strong>послід птиці</strong> (або кадр нечіткий / сторонній предмет).<br/>
        Модель не ставить діагноз, щоб уникнути помилки. Зробіть чітке фото саме посліду птиці при нормальному світлі.
      </p>`;
      resultCard.classList.remove("hidden");
      topDiseaseCard.classList.add("hidden");
      setStatus("error", "Низька впевненість");
      return;
    }
    topTitle.textContent = top.disease.titleUk;
    topTitle.style.color = top.disease.color;
    topPercent.textContent = `${(top.prob * 100).toFixed(1)}%`;

    barsContainer.innerHTML = ranked
      .map(
        (r) => `
      <div class="bar-row">
        <div class="bar-label">
          <span>${r.disease.titleUk}</span>
          <strong style="color:${r.disease.color};">${(r.prob * 100).toFixed(1)}%</strong>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="width:${(r.prob * 100).toFixed(1)}%; background:${r.disease.color};"></div>
        </div>
      </div>`
      )
      .join("");

    resultCard.classList.remove("hidden");
    topDiseaseCard.innerHTML = "";
    topDiseaseCard.appendChild(renderDiseaseCard(top.disease));
    topDiseaseCard.classList.remove("hidden");
    topDiseaseCard.classList.remove("card");
    setStatus("ready", "Готово");
  } catch (err) {
    setStatus("error", err.message || "Помилка аналізу");
    alert("Помилка аналізу: " + (err.message || err));
  }
}

// UI events
document.getElementById("cameraBtn").addEventListener("click", () => cameraInput.click());
document.getElementById("galleryBtn").addEventListener("click", () => galleryInput.click());
document.getElementById("retryCameraBtn").addEventListener("click", () => cameraInput.click());
document.getElementById("retryGalleryBtn").addEventListener("click", () => galleryInput.click());
document.getElementById("refBtn").addEventListener("click", () => {
  populateReference();
  showView("ref");
});
document.getElementById("backHomeFromResult").addEventListener("click", () => showView("home"));
document.getElementById("backHomeFromRef").addEventListener("click", () => showView("home"));
document.getElementById("aboutBtn").addEventListener("click", () => aboutModal.classList.remove("hidden"));
document.getElementById("closeAboutBtn").addEventListener("click", () => aboutModal.classList.add("hidden"));
aboutModal.addEventListener("click", (e) => {
  if (e.target === aboutModal) aboutModal.classList.add("hidden");
});

cameraInput.addEventListener("change", (e) => analyzeImageFile(e.target.files?.[0]));
galleryInput.addEventListener("change", (e) => analyzeImageFile(e.target.files?.[0]));

// Register Service Worker for offline use
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("./sw.js").catch(() => {});
}

// Preload model on start
initModel().catch((err) => {
  setStatus("error", "Офлайн-модель ще не готова");
  console.error(err);
});
