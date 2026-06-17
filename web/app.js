/**
 * app.js - Tradutor de Libras (WebSocket + Python backend)
 * Pipeline: câmera → JPEG → WebSocket → Python (MediaPipe + GRU) → resultado
 */

//  configurações 
const CONFIG = {
  wsUrl:        'ws://localhost:8765',
  classesPath:  '../data/classes.json',
  minConfidence: 0.80,
  stableFrames:  8,
  postSpeakMs:   2000,
  sendFps:       10,
  jpegQuality:   0.5,
  sendWidth:     160,
  sendHeight:    120,
};

//  estado 
let ws          = null;
let classes     = [];
let stableCount = 0;
let stableLabel = '';
let sending     = false;
let sendInterval= null;
let blocked     = false;

// Modo frase
let phraseMode  = false;
let phraseWords = [];   // palavras coletadas na frase atual

//  gramática local 
const GRAMMAR = {
  substantivo: ['aluno','america','bala','banco','banheiro','barulho',
                'espelho','esquina','filho','maca','sapo','vacina'],
  verbo:       ['acontecer','aproveitar','conhecer'],
  adjetivo:    ['amarelo','ruim'],
  sentimento:  ['medo','vontade'],   // substantivos abstratos com "ter"
  numeral:     ['cinco'],
};

// Artigos por palavra (masculino/feminino)
const ARTIGO = {
  aluno:'o', america:'a', bala:'a', banco:'o', banheiro:'o', barulho:'o',
  espelho:'o', esquina:'a', filho:'o', maca:'a', sapo:'o', vacina:'a',
  medo:'o', vontade:'a', amarelo:'', ruim:'',
};

function tipoDA(palavra) {
  for (const [tipo, lista] of Object.entries(GRAMMAR))
    if (lista.includes(palavra)) return tipo;
  return 'desconhecido';
}

function comArtigo(palavra) {
  const art = ARTIGO[palavra] || 'o';
  return art ? `${art} ${palavra}` : palavra;
}

/**
 * buildPhrase(words)
 * Recebe array de palavras e retorna frase coesa em português.
 * Regras aplicadas em ordem de prioridade.
 */
function buildPhrase(words) {
  if (words.length === 0) return '';
  if (words.length === 1) {
    const w = words[0];
    const t = tipoDA(w);
    if (t === 'verbo')      return `${w}`;
    if (t === 'numeral')    return `${w}`;
    if (t === 'adjetivo')   return `algo ${w}`;
    if (t === 'sentimento') return `tenho ${comArtigo(w)}`;
    return comArtigo(w);
  }

  const tipos = words.map(tipoDA);

  //  padrões de 2 palavras (NÃO TOCA7 AQUI, NÃO SEI PORQUE FUNCIONA MELHOR ASSIM!!! MAS FUNCIONA)

  // numeral + substantivo → "cinco alunos"
  if (words.length === 2 && tipos[0] === 'numeral' && tipos[1] === 'substantivo')
    return `${words[0]} ${words[1]}s`;

  // substantivo + numeral → "cinco alunos"
  if (words.length === 2 && tipos[0] === 'substantivo' && tipos[1] === 'numeral')
    return `${words[1]} ${words[0]}s`;

  // substantivo + adjetivo → "o sapo é amarelo"
  if (words.length === 2 && tipos[0] === 'substantivo' && tipos[1] === 'adjetivo')
    return `${comArtigo(words[0])} é ${words[1]}`;

  // adjetivo + substantivo → "o banco é ruim"
  if (words.length === 2 && tipos[0] === 'adjetivo' && tipos[1] === 'substantivo')
    return `${comArtigo(words[1])} é ${words[0]}`;

  // substantivo + sentimento → "o filho tem medo"
  if (words.length === 2 && tipos[0] === 'substantivo' && tipos[1] === 'sentimento')
    return `${comArtigo(words[0])} tem ${comArtigo(words[1])}`;

  // sentimento + substantivo → "o aluno tem vontade"
  if (words.length === 2 && tipos[0] === 'sentimento' && tipos[1] === 'substantivo')
    return `${comArtigo(words[1])} tem ${comArtigo(words[0])}`;

  // verbo + substantivo → "eu conheço o aluno"
  if (words.length === 2 && tipos[0] === 'verbo' && tipos[1] === 'substantivo')
    return conjugarVerboSubst(words[0], words[1]);

  // substantivo + verbo → "o barulho está acontecendo"
  if (words.length === 2 && tipos[0] === 'substantivo' && tipos[1] === 'verbo')
    return conjugarSubstVerbo(words[0], words[1]);

  // verbo + adjetivo → "algo ruim está acontecendo"
  if (words.length === 2 && tipos[0] === 'verbo' && tipos[1] === 'adjetivo')
    return `algo ${words[1]} está ${gerundio(words[0])}`;

  // adjetivo + verbo
  if (words.length === 2 && tipos[0] === 'adjetivo' && tipos[1] === 'verbo')
    return `algo ${words[0]} está ${gerundio(words[1])}`;

  // verbo + sentimento → "aproveite a vontade"
  if (words.length === 2 && tipos[0] === 'verbo' && tipos[1] === 'sentimento')
    return `${imperativo(words[0])} ${comArtigo(words[1])}`;

  // dois substantivos → "o sapo e o banco"
  if (words.length === 2 && tipos[0] === 'substantivo' && tipos[1] === 'substantivo')
    return `${comArtigo(words[0])} e ${comArtigo(words[1])}`;

  //  padrões de 3 palavras 

  // subst + verbo + subst → "o aluno conhece o banco"
  if (words.length === 3 && tipos[0] === 'substantivo'
      && tipos[1] === 'verbo' && tipos[2] === 'substantivo')
    return `${comArtigo(words[0])} ${conjugar(words[1])} ${comArtigo(words[2])}`;

  // subst + verbo + adjetivo → "o filho está acontecendo algo ruim"
  if (words.length === 3 && tipos[0] === 'substantivo'
      && tipos[1] === 'verbo' && tipos[2] === 'adjetivo')
    return `${comArtigo(words[0])} está ${gerundio(words[1])} algo ${words[2]}`;

  // subst + adjetivo + verbo
  if (words.length === 3 && tipos[0] === 'substantivo'
      && tipos[1] === 'adjetivo' && tipos[2] === 'verbo')
    return `${comArtigo(words[0])} ${words[1]} está ${gerundio(words[2])}`;

  // verbo + subst + adjetivo → "aproveite o banco ruim"
  if (words.length === 3 && tipos[0] === 'verbo'
      && tipos[1] === 'substantivo' && tipos[2] === 'adjetivo')
    return `${imperativo(words[0])} ${comArtigo(words[1])} ${words[2]}`;

  // numeral + subst + adjetivo → "cinco sapos amarelos"
  if (words.length === 3 && tipos[0] === 'numeral'
      && tipos[1] === 'substantivo' && tipos[2] === 'adjetivo')
    return `${words[0]} ${words[1]}s ${words[2]}s`;

  // subst + sentimento + verbo → "o filho tem vontade de aproveitar"
  if (words.length === 3 && tipos[0] === 'substantivo'
      && tipos[1] === 'sentimento' && tipos[2] === 'verbo')
    return `${comArtigo(words[0])} tem ${comArtigo(words[1])} de ${words[2]}`;

  //  fallback: concatena com "e" 
  return words.map(w => {
    const t = tipoDA(w);
    if (t === 'substantivo') return comArtigo(w);
    if (t === 'sentimento')  return comArtigo(w);
    return w;
  }).join(', ');
}

//  helpers de conjugação 
function conjugar(verbo) {
  const map = { acontecer: 'acontece', aproveitar: 'aproveita', conhecer: 'conhece' };
  return map[verbo] || verbo;
}
function gerundio(verbo) {
  const map = { acontecer: 'acontecendo', aproveitar: 'aproveitando', conhecer: 'conhecendo' };
  return map[verbo] || verbo + 'ndo';
}
function imperativo(verbo) {
  const map = { acontecer: 'aconteça', aproveitar: 'aproveite', conhecer: 'conheça' };
  return map[verbo] || verbo;
}
function conjugarVerboSubst(verbo, subst) {
  if (verbo === 'conhecer')   return `eu conheço ${comArtigo(subst)}`;
  if (verbo === 'aproveitar') return `aproveite ${comArtigo(subst)}`;
  if (verbo === 'acontecer')  return `${comArtigo(subst)} está acontecendo`;
  return `${verbo} ${comArtigo(subst)}`;
}
function conjugarSubstVerbo(subst, verbo) {
  if (verbo === 'acontecer')  return `${comArtigo(subst)} está acontecendo`;
  if (verbo === 'aproveitar') return `${comArtigo(subst)} está aproveitando`;
  if (verbo === 'conhecer')   return `${comArtigo(subst)} conhece`;
  return `${comArtigo(subst)} ${conjugar(verbo)}`;
}

//  elementos DOM 
const videoEl       = document.getElementById('video');
const canvasEl      = document.getElementById('canvas');
const ctx           = canvasEl.getContext('2d');
const loadingEl     = document.getElementById('loading-overlay');
const loadingMsgEl  = document.getElementById('loading-msg');
const predLabelEl   = document.getElementById('pred-label');
const predConfEl    = document.getElementById('pred-conf');
const predBoxEl     = document.getElementById('prediction-box');
const btnSpeak      = document.getElementById('btn-speak');
const btnClear      = document.getElementById('btn-clear');
const chkAutoSpeak  = document.getElementById('chk-auto-speak');
const chkPhrase     = document.getElementById('chk-phrase-mode');
const phrasePanel   = document.getElementById('phrase-panel');
const phraseWordsEl = document.getElementById('phrase-words');
const btnUndoWord   = document.getElementById('btn-undo-word');
const historyList   = document.getElementById('history-list');
const historyTitle  = document.getElementById('history-title');

// inicialização 
async function init() {
  setLoading('Carregando classes...');
  const resp = await fetch(CONFIG.classesPath);
  const cfg  = await resp.json();
  classes = cfg.classes;

  setLoading('Iniciando câmera...');
  await startCamera();

  setLoading('Conectando ao servidor Python...');
  await connectWS();

  hideLoading();
}

// câmera 
async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: 640, height: 480, facingMode: 'user', frameRate: { ideal: 30 } }
  });
  videoEl.srcObject = stream;
  await new Promise(r => videoEl.onloadedmetadata = r);
  canvasEl.width  = videoEl.videoWidth;
  canvasEl.height = videoEl.videoHeight;
  requestAnimationFrame(renderLoop);
}

function renderLoop() {
  requestAnimationFrame(renderLoop);
  ctx.save();
  ctx.translate(canvasEl.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(videoEl, 0, 0);
  ctx.restore();
}

//  WebSocket 
function connectWS() {
  return new Promise((resolve, reject) => {
    ws = new WebSocket(CONFIG.wsUrl);
    ws.onopen = () => { startSending(); resolve(); };
    ws.onmessage = (e) => { onPrediction(JSON.parse(e.data)); sending = false; };
    ws.onerror = () => reject(new Error('Não foi possível conectar ao servidor Python.\nRode: python scripts/server.py'));
    ws.onclose = () => {
      clearInterval(sendInterval);
      setTimeout(() => connectWS().catch(() => {}), 2000);
    };
  });
}

// envio de frames 
function startSending() {
  sendInterval = setInterval(sendFrame, 1000 / CONFIG.sendFps);
}

const offscreen = document.createElement('canvas');
offscreen.width  = CONFIG.sendWidth;
offscreen.height = CONFIG.sendHeight;
const offCtx = offscreen.getContext('2d');

function sendFrame() {
  if (!ws || ws.readyState !== WebSocket.OPEN || sending) return;
  offCtx.drawImage(videoEl, 0, 0, CONFIG.sendWidth, CONFIG.sendHeight);
  offscreen.toBlob(blob => {
    if (!blob || !ws || ws.readyState !== WebSocket.OPEN) return;
    blob.arrayBuffer().then(buf => { ws.send(buf); sending = true; });
  }, 'image/jpeg', CONFIG.jpegQuality);
}

// processa predição recebida 
function onPrediction(data) {
  if (!data.hands) {
    resetStability();
    showPrediction('—', null);
    return;
  }
  if (!data.label) {
    showPrediction('...', null);
    return;
  }
  showPrediction(data.label, data.confidence);
  updateStability(data.label);
}

// estabilidade 
function updateStability(label) {
  if (label === stableLabel) {
    stableCount++;
  } else {
    stableLabel = label;
    stableCount = 1;
  }
  if (stableCount === CONFIG.stableFrames && !blocked) {
    confirmSign(label);
  }
}

function resetStability() {
  stableLabel = '';
  stableCount = 0;
}

// confirma sinal
function confirmSign(label) {
  blocked = true;
  resetStability();

  if (phraseMode) {
    // Modo frase: adiciona palavra ao buffer
    phraseWords.push(label);
    renderPhraseWords();
    // Delay menor no modo frase (não fala a palavra, só acumula)
    setTimeout(() => { blocked = false; }, 1000);
  } else {
    // Modo palavra normal
    addToHistory(label);
    btnSpeak.disabled     = false;
    btnSpeak.dataset.word = label;
    if (chkAutoSpeak.checked) {
      speakAndWait(label);
    } else {
      setTimeout(() => { blocked = false; }, CONFIG.postSpeakMs);
    }
  }
}

// fala e aguarda 
function speakAndWait(text, onDone) {
  if (!window.speechSynthesis) {
    if (onDone) onDone();
    else setTimeout(() => { blocked = false; }, CONFIG.postSpeakMs);
    return;
  }
  speechSynthesis.cancel();
  const utt  = new SpeechSynthesisUtterance(text);
  utt.lang   = 'pt-BR';
  utt.rate   = 0.95;
  utt.onend  = () => { if (onDone) onDone(); else setTimeout(() => { blocked = false; }, CONFIG.postSpeakMs); };
  utt.onerror= () => { if (onDone) onDone(); else setTimeout(() => { blocked = false; }, CONFIG.postSpeakMs); };
  speechSynthesis.speak(utt);
}

// modo frase
function togglePhraseMode(active) {
  phraseMode = active;
  phrasePanel.classList.toggle('hidden', !active);
  historyTitle.textContent = active ? 'Histórico de frases' : 'Histórico de palavras';

  if (!active) {
    // Ao desativar, descarta frase em andamento sem falar
    phraseWords = [];
    renderPhraseWords();
  }
}

function renderPhraseWords() {
  if (phraseWords.length === 0) {
    phraseWordsEl.innerHTML = '<span class="phrase-placeholder">Faça sinais para compor a frase...</span>';
    return;
  }
  phraseWordsEl.innerHTML = phraseWords
    .map((w, i) => `<span class="phrase-word-tag" data-index="${i}">${w}</span>`)
    .join('<span class="phrase-plus">+</span>');
}

function concludePhrase() {
  if (phraseWords.length === 0) return;

  const frase = buildPhrase(phraseWords);
  if (!frase) return;

  // Feedback visual de conclusão
  phrasePanel.classList.add('phrase-concluding');
  setTimeout(() => phrasePanel.classList.remove('phrase-concluding'), 800);

  // Adiciona ao histórico de frases
  addToHistory(frase, true);

  // Fala a frase
  blocked = true;
  speakAndWait(frase, () => {
    setTimeout(() => { blocked = false; }, CONFIG.postSpeakMs);
  });

  // Reseta buffer
  phraseWords = [];
  renderPhraseWords();
}

// UI 
function showPrediction(label, conf) {
  predLabelEl.textContent = label;
  predConfEl.textContent  = conf ? `${(conf * 100).toFixed(0)}%` : '';
  predBoxEl.classList.toggle('active', label !== '—');
}

function addToHistory(text, isPhrase = false) {
  const tag = document.createElement('span');
  tag.className   = isPhrase ? 'history-tag phrase-tag' : 'history-tag';
  tag.textContent = text;
  historyList.prepend(tag);
  while (historyList.children.length > 20) historyList.lastChild.remove();
}

// eventos 
chkPhrase.addEventListener('change', () => togglePhraseMode(chkPhrase.checked));

btnUndoWord.addEventListener('click', () => {
  if (phraseWords.length > 0) {
    phraseWords.pop();
    renderPhraseWords();
  }
});

btnSpeak.addEventListener('click', () => {
  if (btnSpeak.dataset.word) speakAndWait(btnSpeak.dataset.word);
});

btnClear.addEventListener('click', () => {
  historyList.innerHTML = '';
  phraseWords  = [];
  blocked      = false;
  stableCount  = 0;
  stableLabel  = '';
  renderPhraseWords();
  showPrediction('—', null);
  btnSpeak.disabled = true;
  speechSynthesis.cancel();
});

// Tecla P — conclui a frase
document.addEventListener('keydown', (e) => {
  if (e.key === 'p' || e.key === 'P') {
    if (phraseMode) concludePhrase();
  }
});

// helpers
function setLoading(msg) {
  loadingMsgEl.textContent = msg;
  loadingEl.classList.remove('hidden');
}
function hideLoading() {
  loadingEl.classList.add('hidden');
}

init().catch(err => {
  setLoading(`Erro: ${err.message}`);
  console.error(err);
});