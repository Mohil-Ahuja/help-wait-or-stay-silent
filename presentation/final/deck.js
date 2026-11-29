(function () {
  var slides = Array.prototype.slice.call(document.querySelectorAll('.slide'));
  var canvas = document.getElementById('canvas'), cnt = document.getElementById('cnt');
  var np = document.getElementById('npanel'), rib = document.getElementById('ribwrap');
  var veil = document.getElementById('rbveil'), head = document.getElementById('rbhead');
  var W = veil ? +veil.getAttribute('width') : 1440;
  var mains = slides.filter(function (s) { return s.dataset.main === '1'; }).length;
  var i = 0;
  function fit() {
    var st = document.getElementById('stage');
    var w = st.clientWidth || window.innerWidth, h = st.clientHeight || window.innerHeight;
    var s = Math.min(w / 1600, h / 900);
    canvas.style.transform = 'scale(' + s + ') translate(-50%,-50%)';
  }
  function show(n, push) {
    n = Math.max(0, Math.min(slides.length - 1, n));
    slides[i].classList.remove('active'); i = n; slides[i].classList.add('active');
    var main = slides[i].dataset.main === '1';
    var p = main ? i / Math.max(1, mains - 1) : 1;
    if (veil) { veil.setAttribute('x', (p * W).toFixed(1)); veil.setAttribute('width', W); head.setAttribute('transform', 'translate(' + (p * W).toFixed(1) + ',0)'); }
    rib.classList.toggle('off', i === 0);
    cnt.textContent = (i + 1) + ' / ' + slides.length;
    var a = slides[i].querySelector('.notes'); np.innerHTML = a ? a.innerHTML : '';
    if (push !== false) { try { history.replaceState(null, '', '#s' + (i + 1)); } catch (e) { location.hash = 's' + (i + 1); } }
  }
  function fromHash() { var m = /^#s(\d+)$/.exec(location.hash); return m ? +m[1] - 1 : 0; }
  document.addEventListener('keydown', function (e) {
    if (e.key === 'ArrowRight' || e.key === 'PageDown' || e.key === ' ') { e.preventDefault(); show(i + 1); }
    else if (e.key === 'ArrowLeft' || e.key === 'PageUp') { e.preventDefault(); show(i - 1); }
    else if (e.key === 'Home') show(0); else if (e.key === 'End') show(mains - 1);
    else if (e.key === 'n' || e.key === 'N') np.hidden = !np.hidden;
    else if (e.key === 'f' || e.key === 'F') { if (document.fullscreenElement) document.exitFullscreen(); else if (document.documentElement.requestFullscreen) document.documentElement.requestFullscreen().catch(function () {}); }
  });
  document.getElementById('next').onclick = function () { show(i + 1); };
  document.getElementById('prev').onclick = function () { show(i - 1); };
  document.getElementById('ntog').onclick = function () { np.hidden = !np.hidden; };
  var x0 = null;
  document.addEventListener('touchstart', function (e) { x0 = e.touches[0].clientX; }, { passive: true });
  document.addEventListener('touchend', function (e) { if (x0 === null) return; var dx = e.changedTouches[0].clientX - x0; if (Math.abs(dx) > 50) show(i + (dx < 0 ? 1 : -1)); x0 = null; });
  window.addEventListener('resize', fit);
  window.addEventListener('hashchange', function () { show(fromHash(), false); });
  fit(); slides[0].classList.add('active'); show(fromHash(), false);
})();
