// Result carousels: one sample at a time, arrows to switch.
// Comparison samples draw each method from a video atlas onto a canvas,
// with a draggable divider revealing the source projection on the left.
(function () {
  const DATA = JSON.parse(document.getElementById('results-data').textContent);
  const METHODS = ['Vista4D', 'Manifold4D', 'Holo4D', 'Ours'];

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text) e.textContent = text;
    return e;
  }

  // Mobile browsers autoplay only muted inline videos, set as attributes.
  function prepVideo(v) {
    v.muted = true; v.defaultMuted = true; v.loop = true; v.playsInline = true; v.preload = 'auto';
    ['muted', 'playsinline', 'webkit-playsinline', 'loop'].forEach(a => v.setAttribute(a, ''));
  }

  function setupCarousel(root) {
    const group = DATA[root.dataset.group];
    const stage = root.querySelector('.rc-stage');
    const nameEl = root.querySelector('.rc-name');
    const countEl = root.querySelector('.rc-count');
    const dots = [...root.querySelectorAll('.rc-dot')];
    let index = 0, reveal = 0.32, visible = false, raf = 0;
    let video, panes = [];

    function draw() {
      if (!video || group.kind !== 'compare') return;
      const c = group.cases[index];
      const [tw, th] = c.tile;
      if (video.readyState >= 2) {
        const [px, py] = c.slots.Projection;
        panes.forEach(p => {
          const ctx = p.ctx, cut = Math.round(reveal * tw);
          const [mx, my] = c.slots[p.method];
          ctx.drawImage(video, mx, my, tw, th, 0, 0, tw, th);
          if (cut > 0) ctx.drawImage(video, px, py, cut, th, 0, 0, cut, th);
        });
      }
      panes.forEach(p => {
        p.handle.style.left = (reveal * 100) + '%';
        p.pct.textContent = Math.round(reveal * 100) + '%';
      });
    }

    // Redraw once per decoded video frame (16 fps) rather than every display frame.
    // A token keeps a single redraw chain alive when play fires repeatedly.
    let chain = 0;
    function loop(v, id) {
      if (id !== chain || v !== video || !visible || v.paused) return;
      draw();
      schedule(v, id);
    }
    function schedule(v, id) {
      if (v.requestVideoFrameCallback) v.requestVideoFrameCallback(() => loop(v, id));
      else raf = requestAnimationFrame(() => loop(v, id));
    }
    function startDraw() { cancelAnimationFrame(raf); schedule(video, ++chain); }

    function bindDrag(wrap) {
      const move = e => {
        const r = wrap.getBoundingClientRect();
        reveal = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
        draw();
      };
      wrap.addEventListener('pointerdown', e => {
        wrap.setPointerCapture(e.pointerId); move(e);
        wrap.addEventListener('pointermove', move);
      });
      const stop = () => wrap.removeEventListener('pointermove', move);
      wrap.addEventListener('pointerup', stop);
      wrap.addEventListener('pointercancel', stop);
    }

    function tryPlay() {
      if (!video) return;
      const v = video;
      v.play().then(() => {
        const t = stage.querySelector('.rc-tap'); if (t) t.remove();
      }).catch(() => {
        if (v !== video || stage.querySelector('.rc-tap')) return;
        const tap = el('button', 'rc-tap');
        tap.type = 'button';
        tap.appendChild(el('span', '', '\u25B6 Tap to play'));
        tap.addEventListener('click', () => { tap.remove(); v.play().catch(() => {}); });
        stage.appendChild(tap);
      });
    }

    function show(i) {
      index = (i + group.cases.length) % group.cases.length;
      const c = group.cases[index];
      nameEl.textContent = c.tag ? `${c.title} (${c.tag})` : c.title;
      countEl.textContent = `${index + 1} / ${group.cases.length}`;
      dots.forEach((d, k) => d.classList.toggle('is-active', k === index));
      stage.innerHTML = '';
      panes = [];
      if (group.kind === 'compare') {
        reveal = (c.reveal ?? 32) / 100;
        video = el('video', 'rc-source');
        prepVideo(video);
        video.src = `static/videos/atlas/${c.id}.mp4`;
        stage.appendChild(video);
        const grid = el('div', 'rc-grid');
        METHODS.forEach(m => {
          const pane = el('div', 'rc-pane');
          pane.appendChild(el('div', 'rc-label' + (m === 'Ours' ? ' is-ours' : ''), m));
          const wrap = el('div', 'rc-wipe');
          const canvas = el('canvas');
          canvas.width = c.tile[0]; canvas.height = c.tile[1];
          wrap.appendChild(canvas);
          const handle = el('div', 'rc-handle');
          handle.appendChild(el('span', '', '↔'));
          wrap.appendChild(handle);
          const tags = el('div', 'rc-tags');
          tags.appendChild(el('span', '', 'Source projection'));
          const pct = el('span', 'rc-pct');
          tags.appendChild(pct);
          tags.appendChild(el('span', '', 'Generation'));
          wrap.appendChild(tags);
          bindDrag(wrap);
          pane.appendChild(wrap);
          grid.appendChild(pane);
          panes.push({ method: m, ctx: canvas.getContext('2d'), handle, pct });
        });
        stage.appendChild(grid);
        video.addEventListener('loadeddata', draw);
        video.addEventListener('play', startDraw);
      } else {
        const labels = el('div', 'rc-applabels');
        labels.appendChild(el('div', 'rc-label', 'Source video'));
        labels.appendChild(el('div', 'rc-label is-ours', 'Reshot video'));
        stage.appendChild(labels);
        video = el('video', 'rc-appvideo');
        prepVideo(video);
        video.src = `static/videos/results/${c.id}.mp4`;
        stage.appendChild(video);
      }
      if (visible) tryPlay();
    }

    root.querySelector('.rc-prev').addEventListener('click', () => show(index - 1));
    root.querySelector('.rc-next').addEventListener('click', () => show(index + 1));
    dots.forEach((d, k) => d.addEventListener('click', () => show(k)));

    new IntersectionObserver(entries => {
      entries.forEach(e => {
        visible = e.isIntersecting;
        if (!video) return;
        if (visible) tryPlay(); else video.pause();
      });
    }, { rootMargin: '100px 0px', threshold: 0.05 }).observe(stage);

    show(0);
  }

  document.querySelectorAll('.result-carousel').forEach(setupCarousel);
})();
