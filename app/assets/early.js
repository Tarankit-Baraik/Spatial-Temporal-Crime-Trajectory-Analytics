// Runs once per visit. Fetches the code for charts and tables while the visitor reads the first page, not after the first click.
export default function ({ data }) {
  const main = document.querySelector('script[type="module"][src*="/index."]'), idle = window.requestIdleCallback || ((f) => setTimeout(f, 200));
  if (!main || window.early) return;
  window.early = true;
  const next = () => { const file = data.shift(); if (file) idle(() => import(new URL(file, main.src)).catch(() => {}).then(next)); };
  setTimeout(next, 1200);
  // Streamlit leaves the menu open over the page on a phone
  document.addEventListener("click", (e) => {
    if (innerWidth < 768 && e.target.closest('[data-testid="stSidebarNavLink"]')) document.querySelector('[data-testid="stSidebarCollapseButton"] button')?.click();
  });
}
