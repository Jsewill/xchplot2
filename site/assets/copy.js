for (const button of document.querySelectorAll("button[data-id]")) {
  const block = document.getElementById(button.dataset.id);
  const normal = button.textContent;
  let timer;
  button.hidden = false;
  button.addEventListener("click", async () => {
    let ok = false;
    try {
      await navigator.clipboard.writeText(block.textContent);
      ok = true;
    } catch {
      const range = document.createRange();
      range.selectNodeContents(block);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
    }
    const message = ok ? "Copied" : "Selected • use Copy";
    document.getElementById("message").textContent = message;
    button.textContent = message;
    clearTimeout(timer);
    timer = setTimeout(() => {
      button.textContent = normal;
    }, 2200);
  });
}
