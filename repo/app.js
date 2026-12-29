// === НАСТРОЙКИ ===
// Сверьте порядок с dataset.class_to_idx в вашем коде обучения!
const CLASSES = ["al_cast", "al_deformed", "titanium"];
const IMAGE_SIZE = 224;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

const CLASS_META = {
  al_cast: {
    label: "Литой алюминий",
    color: "#f59e0b",
    image: "./assets/al_cast.jpg",
  },
  al_deformed: {
    label: "Деформируемый алюминий",
    color: "#06b6d4",
    image: "./assets/al_deformed.jpg",
  },
  titanium: {
    label: "Титан",
    color: "#8b5cf6",
    image: "./assets/titanium.jpg",
  },
};

const FREE_LIMIT = 2;
const STORAGE_KEY = "alloy_free_uses";

// Перенесите сюда ваши рабочие значения из старого app.js!
const SUPABASE_URL = "https://tntklifqsliqtifhbukf.supabase.co";
const SUPABASE_ANON_KEY = "sb_publishable_-HSyrHbhKVRNvVST87-muQ_cNreBSgz";

// === НАСТРОЙКА ONNX RUNTIME ДЛЯ GITHUB PAGES ===
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/";

// === ИНИЦИАЛИЗАЦИЯ SUPABASE ===
let supabaseClient = null;
const isSupabaseConfigured =
  SUPABASE_URL.startsWith("https://") &&
  !SUPABASE_URL.includes("ВАШ_ПРОЕКТ") &&
  !SUPABASE_ANON_KEY.includes("ВАШ_ПУБЛИЧНЫЙ");

if (isSupabaseConfigured) {
  supabaseClient = window.supabase.createClient(
    SUPABASE_URL,
    SUPABASE_ANON_KEY
  );
}

let session = null;
let currentAuthSession = null;
let currentPreviewUrl = null;

// Элементы интерфейса
const modelStatus = document.getElementById("modelStatus");
const modelStatusText = document.getElementById("modelStatusText");
const imageInput = document.getElementById("imageInput");
const dropZone = document.getElementById("dropZone");
const dropPlaceholder = document.getElementById("dropPlaceholder");
const preview = document.getElementById("preview");
const fileNameLabel = document.getElementById("fileNameLabel");
const resetBtn = document.getElementById("resetBtn");
const predictBtn = document.getElementById("predictBtn");

const resultEmpty = document.getElementById("resultEmpty");
const resultBox = document.getElementById("resultBox");
const winnerCard = document.getElementById("winnerCard");
const winnerThumb = document.getElementById("winnerThumb");
const topClassName = document.getElementById("topClassName");
const topClassCode = document.getElementById("topClassCode");
const topClassPct = document.getElementById("topClassPct");
const probList = document.getElementById("probList");

const triesInfo = document.getElementById("triesInfo");
const openAuthBtn = document.getElementById("openAuthBtn");
const logoutBtn = document.getElementById("logoutBtn");
const authModal = document.getElementById("authModal");
const closeAuthBtn = document.getElementById("closeAuthBtn");
const emailInput = document.getElementById("emailInput");
const passwordInput = document.getElementById("passwordInput");
const signInBtn = document.getElementById("signInBtn");
const signUpBtn = document.getElementById("signUpBtn");
const authMessage = document.getElementById("authMessage");

// === ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ===
function setStatus(state, text) {
  modelStatus.classList.remove("status-loading", "status-ready", "status-error");
  modelStatus.classList.add(`status-${state}`);
  modelStatusText.textContent = text;
}

function getMeta(classKey) {
  return (
    CLASS_META[classKey] || {
      label: classKey,
      color: "#3b82f6",
      image: "",
    }
  );
}

// === РАБОТА С ЛИМИТОМ ПОПЫТОК ===
function getFreeUses() {
  return parseInt(localStorage.getItem(STORAGE_KEY) || "0", 10);
}

function incrementFreeUses() {
  const next = getFreeUses() + 1;
  localStorage.setItem(STORAGE_KEY, String(next));
  updateUserBar();
}

function updateUserBar() {
  if (currentAuthSession) {
    triesInfo.textContent = currentAuthSession.user.email;
    openAuthBtn.hidden = true;
    logoutBtn.hidden = false;
  } else {
    const left = Math.max(0, FREE_LIMIT - getFreeUses());
    triesInfo.textContent = `Бесплатных попыток: ${left}`;
    openAuthBtn.hidden = false;
    logoutBtn.hidden = true;
  }
}

// === ЗАГРУЗКА МОДЕЛИ ===
async function initModel() {
  try {
    session = await ort.InferenceSession.create("./nn_engine/model.onnx", {
      executionProviders: ["wasm"],
    });
    setStatus("ready", "Модель готова к работе (вычисления идут в вашем браузере)");
    if (preview.src && !preview.hidden) {
      predictBtn.disabled = false;
    }
  } catch (err) {
    console.error(err);
    setStatus(
      "error",
      "Не удалось загрузить ./nn_engine/model.onnx — проверьте путь и консоль (F12)"
    );
  }
}

// === ВЫБОР И СБРОС ИЗОБРАЖЕНИЯ ===
function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) return;

  if (currentPreviewUrl) URL.revokeObjectURL(currentPreviewUrl);
  currentPreviewUrl = URL.createObjectURL(file);

  preview.onload = () => {
    dropPlaceholder.hidden = true;
    preview.hidden = false;
    fileNameLabel.textContent = `Файл: ${file.name}`;
    fileNameLabel.hidden = false;
    resetBtn.hidden = false;
    if (session) predictBtn.disabled = false;
  };
  preview.src = currentPreviewUrl;

  resultBox.hidden = true;
  resultEmpty.hidden = false;
}

function resetUpload() {
  if (currentPreviewUrl) {
    URL.revokeObjectURL(currentPreviewUrl);
    currentPreviewUrl = null;
  }
  imageInput.value = "";
  preview.hidden = true;
  preview.removeAttribute("src");
  dropPlaceholder.hidden = false;
  fileNameLabel.hidden = true;
  resetBtn.hidden = true;
  predictBtn.disabled = true;
  resultBox.hidden = true;
  resultEmpty.hidden = false;
}

// === ПРЕПРОЦЕССИНГ (HWC RGBA -> NCHW Float32) ===
function preprocessImage(imgElement) {
  const canvas = document.createElement("canvas");
  canvas.width = IMAGE_SIZE;
  canvas.height = IMAGE_SIZE;
  const ctx = canvas.getContext("2d");

  ctx.drawImage(imgElement, 0, 0, IMAGE_SIZE, IMAGE_SIZE);

  const { data } = ctx.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE);
  const area = IMAGE_SIZE * IMAGE_SIZE;
  const floatData = new Float32Array(3 * area);

  for (let i = 0; i < area; i++) {
    const r = data[i * 4] / 255.0;
    const g = data[i * 4 + 1] / 255.0;
    const b = data[i * 4 + 2] / 255.0;

    floatData[i] = (r - MEAN[0]) / STD[0];
    floatData[i + area] = (g - MEAN[1]) / STD[1];
    floatData[i + 2 * area] = (b - MEAN[2]) / STD[2];
  }

  return new ort.Tensor("float32", floatData, [1, 3, IMAGE_SIZE, IMAGE_SIZE]);
}

function softmax(logits) {
  const arr = Array.from(logits);
  const maxVal = Math.max(...arr);
  const exps = arr.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

// === ОТРИСОВКА СТАТИСТИКИ ПО 3 КЛАССАМ ===
function renderResults(ranked) {
  const winner = ranked[0];
  const winnerMeta = getMeta(winner.name);
  const winnerPct = (winner.prob * 100).toFixed(1);

  winnerCard.style.setProperty("--winner-color", winnerMeta.color);
  winnerThumb.style.opacity = winnerMeta.image ? "1" : "0";
  winnerThumb.src = winnerMeta.image;
  winnerThumb.alt = winnerMeta.label;
  topClassName.textContent = winnerMeta.label;
  topClassCode.textContent = winner.name;
  topClassPct.textContent = `${winnerPct}%`;

  probList.innerHTML = "";
  const fillsToAnimate = [];

  ranked.forEach((item, index) => {
    const meta = getMeta(item.name);
    const pct = (item.prob * 100).toFixed(1);

    const li = document.createElement("li");
    li.className = index === 0 ? "prob-item is-top" : "prob-item";
    li.style.setProperty("--bar-color", meta.color);

    const header = document.createElement("div");
    header.className = "prob-header";

    const nameGroup = document.createElement("div");
    nameGroup.className = "prob-name-group";

    const swatch = document.createElement("div");
    swatch.className = "prob-swatch";
    if (meta.image) {
      const img = document.createElement("img");
      img.src = meta.image;
      img.alt = meta.label;
      img.addEventListener("error", () => {
        img.style.opacity = "0";
      });
      swatch.append(img);
    }

    const textWrap = document.createElement("div");
    const titleSpan = document.createElement("span");
    titleSpan.className = "prob-title";
    titleSpan.textContent = meta.label;
    const subSpan = document.createElement("span");
    subSpan.className = "prob-sub";
    subSpan.textContent = item.name;
    textWrap.append(titleSpan, subSpan);

    nameGroup.append(swatch, textWrap);

    const pctSpan = document.createElement("span");
    pctSpan.className = "prob-pct";
    pctSpan.textContent = `${pct}%`;

    header.append(nameGroup, pctSpan);

    const bar = document.createElement("div");
    bar.className = "prob-bar";
    const fill = document.createElement("div");
    fill.className = "prob-fill";
    bar.append(fill);

    li.append(header, bar);
    probList.append(li);
    fillsToAnimate.push({ fill, width: `${pct}%` });
  });

  resultEmpty.hidden = true;
  resultBox.hidden = false;

  requestAnimationFrame(() => {
    requestAnimationFrame(() => {
      for (const entry of fillsToAnimate) {
        entry.fill.style.width = entry.width;
      }
    });
  });
}

// === ИНФЕРЕНС ===
async function runPrediction() {
  if (!session || preview.hidden) return;

  if (!currentAuthSession && getFreeUses() >= FREE_LIMIT) {
    authMessage.textContent = "";
    authModal.hidden = false;
    return;
  }

  predictBtn.disabled = true;
  predictBtn.textContent = "Анализ...";

  try {
    const inputTensor = preprocessImage(preview);
    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];

    const outputs = await session.run({ [inputName]: inputTensor });
    const probs = softmax(outputs[outputName].data);

    const ranked = CLASSES.map((name, idx) => ({
      name,
      prob: probs[idx],
    })).sort((a, b) => b.prob - a.prob);

    renderResults(ranked);

    if (!currentAuthSession) {
      incrementFreeUses();
    }
  } catch (err) {
    console.error(err);
    alert("Ошибка при классификации изображения. Проверьте консоль (F12).");
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = "Определить сплав";
  }
}

// === ОБРАБОТЧИКИ СОБЫТИЙ ===
dropZone.addEventListener("click", () => imageInput.click());
dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    imageInput.click();
  }
});

dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("dragover");
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  handleFile(file);
});

imageInput.addEventListener("change", (e) => {
  handleFile(e.target.files?.[0]);
});

resetBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  resetUpload();
});

predictBtn.addEventListener("click", runPrediction);

openAuthBtn.addEventListener("click", () => {
  authMessage.textContent = "";
  authModal.hidden = false;
});

closeAuthBtn.addEventListener("click", () => {
  authModal.hidden = true;
});

authModal.addEventListener("click", (e) => {
  if (e.target === authModal) authModal.hidden = true;
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !authModal.hidden) authModal.hidden = true;
});

signInBtn.addEventListener("click", async () => {
  if (!supabaseClient) {
    authMessage.textContent = "Сначала вставьте SUPABASE_URL и SUPABASE_ANON_KEY в app.js.";
    return;
  }
  const email = emailInput.value.trim();
  const password = passwordInput.value;
  if (!email || !password) {
    authMessage.textContent = "Введите email и пароль.";
    return;
  }

  authMessage.textContent = "Вход...";
  const { error } = await supabaseClient.auth.signInWithPassword({ email, password });
  if (error) {
    authMessage.textContent = error.message;
  } else {
    authModal.hidden = true;
  }
});

signUpBtn.addEventListener("click", async () => {
  if (!supabaseClient) {
    authMessage.textContent = "Сначала вставьте SUPABASE_URL и SUPABASE_ANON_KEY в app.js.";
    return;
  }
  const email = emailInput.value.trim();
  const password = passwordInput.value;
  if (!email || password.length < 6) {
    authMessage.textContent = "Введите email и пароль от 6 символов.";
    return;
  }

  authMessage.textContent = "Регистрация...";
  const { data, error } = await supabaseClient.auth.signUp({ email, password });
  if (error) {
    authMessage.textContent = error.message;
  } else if (!data.session) {
    authMessage.textContent = "Проверьте почту и перейдите по ссылке подтверждения.";
  } else {
    authModal.hidden = true;
  }
});

logoutBtn.addEventListener("click", async () => {
  if (!supabaseClient) return;
  await supabaseClient.auth.signOut();
});

if (supabaseClient) {
  supabaseClient.auth.onAuthStateChange((_event, nextSession) => {
    currentAuthSession = nextSession;
    updateUserBar();
  });
}

// === СТАРТ ===
(async () => {
  if (supabaseClient) {
    const { data } = await supabaseClient.auth.getSession();
    currentAuthSession = data.session;
  }
  updateUserBar();
  await initModel();
})();