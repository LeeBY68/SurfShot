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
      if (visible && !video.paused) raf = requestAnimationFrame(draw);
    }

    function startDraw() { cancelAnimationFrame(raf); raf = requestAnimationFrame(draw); }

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
        Object.assign(video, { muted: true, loop: true, playsInline: true, preload: 'auto' });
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
        Object.assign(video, { muted: true, loop: true, playsInline: true, preload: 'auto' });
        video.src = `static/videos/results/${c.id}.mp4`;
        stage.appendChild(video);
      }
      if (visible) video.play().catch(() => {});
    }

    root.querySelector('.rc-prev').addEventListener('click', () => show(index - 1));
    root.querySelector('.rc-next').addEventListener('click', () => show(index + 1));
    dots.forEach((d, k) => d.addEventListener('click', () => show(k)));

    new IntersectionObserver(entries => {
      entries.forEach(e => {
        visible = e.isIntersecting;
        if (!video) return;
        if (visible) video.play().catch(() => {}); else video.pause();
      });
    }, { rootMargin: '100px 0px', threshold: 0.05 }).observe(stage);

    show(0);
  }

  document.querySelectorAll('.result-carousel').forEach(setupCarousel);
})();
