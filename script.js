document.addEventListener("DOMContentLoaded", function () {

    const themeToggle = document.getElementById("themeToggle");
    const savedTheme = localStorage.getItem("pilassist-theme");

    if (savedTheme === "dark") {
        document.body.classList.add("dark-mode");
    }

    if (themeToggle) {
        themeToggle.innerHTML = document.body.classList.contains("dark-mode")
            ? '<i data-lucide="sun"></i>'
            : '<i data-lucide="moon"></i>';
        lucide.createIcons();
    }

    if (themeToggle) {
        themeToggle.addEventListener("click", function () {
            document.body.classList.toggle("dark-mode");
            localStorage.setItem("pilassist-theme", document.body.classList.contains("dark-mode") ? "dark" : "light");

            // Optional icon switch
            if (document.body.classList.contains("dark-mode")) {
                themeToggle.innerHTML = '<i data-lucide="sun"></i>';
            } else {
                themeToggle.innerHTML = '<i data-lucide="moon"></i>';
            }

            lucide.createIcons(); // Re-render icon
        });
    }

});
