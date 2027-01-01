// Stands in for a chart and asks for the real one when it comes near the screen. Asks again until this panel is replaced.
export default function ({ data, parentElement, setTriggerValue }) {
  const box = parentElement.querySelector(".wait");
  box.style.height = `${data}px`;
  let near = false;
  const ask = () => {
    if (!near) return;
    const now = performance.now();      // Streamlit sends only one of several requests made at the same moment
    window.nextAsk = Math.max((window.nextAsk || 0) + 50, now);
    setTimeout(() => { if (near) setTriggerValue("near", true); }, window.nextAsk - now);
  };
  const watch = new IntersectionObserver(([e]) => { near = e.isIntersecting; ask(); }, { root: box.closest('[data-testid="stMain"]'), rootMargin: "900px 0px" });
  const again = setInterval(ask, 2000);
  watch.observe(box);
  return () => { near = false; watch.disconnect(); clearInterval(again); };
}
