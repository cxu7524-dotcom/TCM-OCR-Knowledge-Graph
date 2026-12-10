"use strict";

let activeReadingSpeech = null;

function stopReadingSpeech(button = activeReadingSpeech?.button) {
  if (!activeReadingSpeech || activeReadingSpeech.button !== button) return;
  const { label } = activeReadingSpeech;
  activeReadingSpeech = null;
  button.textContent = label;
  delete button.dataset.speaking;
  window.speechSynthesis.cancel();
}

function readingSpeechChunks(text) {
  const characters = Array.from(text.trim());
  const chunks = [];
  for (let start = 0; start < characters.length;) {
    let end = Math.min(start + 100, characters.length);
    if (end < characters.length) {
      const pause = characters.slice(start, end).findLastIndex(char => /[。！？；，、：\n]/u.test(char));
      if (pause >= 20) end = start + pause + 1;
    }
    chunks.push(characters.slice(start, end).join(""));
    start = end;
  }
  return chunks;
}

function toggleReadingSpeech(button, text) {
  if (activeReadingSpeech?.button === button) return stopReadingSpeech(button);
  const engine = window.speechSynthesis;
  if (!engine || typeof window.SpeechSynthesisUtterance !== "function") {
    return toast("此浏览器暂不支持朗读。");
  }
  const voices = engine.getVoices().filter(voice => voice.localService && /^zh(?:[-_](?:CN|TW|SG|Hans|Hant))?$/i.test(voice.lang));
  const voice = voices.find(voice => /^(zh[-_]CN|zh[-_]Hans)$/i.test(voice.lang)) || voices[0];
  if (!voice) return toast("未找到本机普通话语音，请在系统语音设置中添加中文语音。");

  stopReadingSpeech();
  const speech = { button, label: button.textContent, chunks: readingSpeechChunks(text), index: 0,
    utterance: null };
  activeReadingSpeech = speech;
  button.textContent = "停止朗读";
  button.dataset.speaking = "true";
  const advance = () => {
    if (activeReadingSpeech !== speech) return;
    if (speech.index === speech.chunks.length) {
      activeReadingSpeech = null;
      button.textContent = speech.label;
      delete button.dataset.speaking;
      return;
    }
    const utterance = new SpeechSynthesisUtterance(speech.chunks[speech.index++]);
    utterance.voice = voice;
    utterance.lang = voice.lang;
    utterance.rate = 0.88;
    utterance.onend = advance;
    utterance.onerror = () => {
      if (activeReadingSpeech !== speech) return;
      stopReadingSpeech(button);
      toast("朗读未完成，请重试或检查系统中文语音。");
    };
    speech.utterance = utterance;
    try { engine.speak(utterance); }
    catch { utterance.onerror(); }
  };
  advance();
}

function pinyinMarkup(text, syllables) {
  if (!syllables) return esc(text);
  return Array.from(text, (char, index) => {
    const tone = syllables[index];
    return tone ? '<ruby class="reading-pinyin">' + esc(char) + '<rt>' + esc(tone) + '</rt></ruby>' : esc(char);
  }).join("");
}

function createReadingAid(pinyinId, speakId, renderText) {
  const pinyin = $(pinyinId), speak = $(speakId);
  let texts = [], syllables = null, shown = false, ticket = 0;
  const updateButtons = () => {
    pinyin.disabled = speak.disabled = !texts.length;
    pinyin.setAttribute("aria-pressed", String(shown));
    pinyin.textContent = shown ? "关闭拼音" : "显示拼音";
  };
  async function loadPinyin() {
    const request = ++ticket;
    pinyin.setAttribute("aria-busy", "true");
    try {
      const result = await post("/api/reading/pinyin", { texts });
      if (request !== ticket) return;
      syllables = result.syllables;
      renderText();
    } catch (error) {
      if (request !== ticket) return;
      shown = false;
      updateButtons();
      toast("无法显示拼音：" + error.message);
    } finally {
      if (request === ticket) pinyin.removeAttribute("aria-busy");
    }
  }

  pinyin.onclick = () => {
    shown = !shown;
    updateButtons();
    if (shown) void loadPinyin();
    else {
      ++ticket;
      syllables = null;
      pinyin.removeAttribute("aria-busy");
      renderText();
    }
  };
  speak.onclick = () => toggleReadingSpeech(speak, texts.join("\n"));

  return {
    update(nextTexts) {
      if (!nextTexts.some(text => text.trim())) nextTexts = [];
      if (nextTexts.length === texts.length && nextTexts.every((text, index) => text === texts[index])) return;
      stopReadingSpeech(speak);
      ++ticket;
      pinyin.removeAttribute("aria-busy");
      texts = nextTexts;
      syllables = null;
      if (!texts.length) shown = false;
      updateButtons();
      if (shown) void loadPinyin();
    },
    tones(index) { return syllables?.[index]; }
  };
}

window.speechSynthesis?.getVoices();
window.addEventListener("pagehide", () => stopReadingSpeech());
