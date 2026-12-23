(() => {
  const stack = document.querySelector(".toast-stack");
  if (!stack) return;

  const dismiss = (toast) => {
    if (toast.classList.contains("is-hiding")) return;
    toast.classList.add("is-hiding");
    window.setTimeout(() => {
      toast.remove();
      if (!stack.querySelector(".toast")) {
        stack.remove();
      }
    }, 260);
  };

  stack.querySelectorAll(".toast").forEach((toast) => {
    const duration = Number(toast.dataset.autodismiss) || 4000;
    let timer = window.setTimeout(() => dismiss(toast), duration);

    toast.addEventListener("mouseenter", () => window.clearTimeout(timer));
    toast.addEventListener("mouseleave", () => {
      timer = window.setTimeout(() => dismiss(toast), 1800);
    });

    const closeBtn = toast.querySelector(".toast-close");
    if (closeBtn) {
      closeBtn.addEventListener("click", () => {
        window.clearTimeout(timer);
        dismiss(toast);
      });
    }
  });
})();
