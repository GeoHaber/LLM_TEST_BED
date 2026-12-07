/* zen-design SSOT preset controller (A. Cupertino Calm | B. Precision Studio | C. Editorial Focus). */
(function () {
  var STORAGE_KEY = 'zen-design-preset';
  var PRESETS = ['cupertino', 'precision', 'editorial'];

  function normalize(value) {
    var raw = String(value || '').trim().toLowerCase();
    return PRESETS.indexOf(raw) !== -1 ? raw : 'cupertino';
  }

  function readStored() {
    try {
      return normalize(localStorage.getItem(STORAGE_KEY));
    } catch (_err) {
      return 'cupertino';
    }
  }

  function syncSelects(preset) {
    var current = normalize(preset || document.documentElement.dataset.zenPreset);
    var nodes = document.querySelectorAll('[data-zen-preset-select]');
    for (var i = 0; i < nodes.length; i += 1) {
      if (nodes[i].value !== current) nodes[i].value = current;
    }
  }

  function setPreset(value) {
    var next = normalize(value);
    document.documentElement.dataset.zenPreset = next;
    try {
      localStorage.setItem(STORAGE_KEY, next);
    } catch (_err) {
      /* Ignore storage quota errors in restricted frames. */
    }
    syncSelects(next);
    try {
      window.dispatchEvent(new CustomEvent('zen-design-change', { detail: { preset: next } }));
    } catch (_err) {
      /* Ignore CustomEvent unsupported environments. */
    }
    return next;
  }

  function cyclePreset() {
    var cur = normalize(document.documentElement.dataset.zenPreset);
    var idx = (PRESETS.indexOf(cur) + 1) % PRESETS.length;
    return setPreset(PRESETS[idx]);
  }

  var initial = readStored();
  document.documentElement.dataset.zenPreset = initial;

  document.addEventListener('DOMContentLoaded', function () {
    syncSelects(readStored());
  });

  document.addEventListener('change', function (evt) {
    var target = evt.target;
    if (target && target.matches && target.matches('[data-zen-preset-select]')) {
      setPreset(target.value);
    }
  });

  document.addEventListener('keydown', function (evt) {
    if (evt.altKey && evt.shiftKey && String(evt.key || '').toLowerCase() === 'd') {
      evt.preventDefault();
      cyclePreset();
    }
  });

  window.ZenDesign = {
    STORAGE_KEY: STORAGE_KEY,
    PRESETS: PRESETS.slice(),
    getPreset: function () { return normalize(document.documentElement.dataset.zenPreset); },
    setPreset: setPreset,
    cyclePreset: cyclePreset,
    syncSelects: syncSelects,
  };
})();
