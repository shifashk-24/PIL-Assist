(function () {
  function status(msg, bad = false) {
    const el = document.getElementById("authStatus");
    if (!el) return;
    el.textContent = msg || "";
    el.style.color = bad ? "#b91c1c" : "#166534";
  }

  async function postJson(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body)
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  const loginForm = document.getElementById("loginForm");
  if (loginForm) {
    loginForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const email = document.getElementById("loginEmail").value.trim();
      const password = document.getElementById("loginPassword").value;
      status("Signing in...");
      try {
        await postJson("/api/auth/login", { email, password });
        window.location.href = "pilgpt.html";
      } catch (err) {
        status(err.message, true);
      }
    });

    const google = document.getElementById("googleBtn");
    if (google) {
      google.addEventListener("click", () => { window.location.href = "/auth/google/start"; });
    }
  }

  const signupForm = document.getElementById("signupForm");
  if (signupForm) {
    signupForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const name = document.getElementById("signupName").value.trim();
      const email = document.getElementById("signupEmail").value.trim();
      const password = document.getElementById("signupPassword").value;
      status("Creating account...");
      try {
        await postJson("/api/auth/signup", { name, email, password });
        window.location.href = "pilgpt.html";
      } catch (err) {
        status(err.message, true);
      }
    });

    const google = document.getElementById("googleBtn");
    if (google) {
      google.addEventListener("click", () => { window.location.href = "/auth/google/start"; });
    }
  }
})();

/*sends login sinup request to backend handles google button*/