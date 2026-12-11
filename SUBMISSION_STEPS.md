# GitHub upload steps

1. On GitHub, create a **public** repository named `zomato-order-intelligence`. Do not add a README/license/gitignore on GitHub because this folder already contains those files.
2. Open Terminal/PowerShell in this project folder.
3. Replace `YOUR-USERNAME` with your GitHub username and run:

```bash
git init
git branch -M main
git add .
git commit -m "Add reproducible synthetic order intelligence project"
git remote add origin https://github.com/YOUR-USERNAME/zomato-order-intelligence.git
git push -u origin main
```

4. The submission link format is `https://github.com/YOUR-USERNAME/zomato-order-intelligence/tree/main`.

**Important:** The course brief requires at least 12 meaningful commits on at least 8 different calendar days between 1 and 20 December 2026. The commands above create only the first genuine commit. Keep making meaningful changes and commits on separate actual days. Do not backdate commits or create empty/fake commits. Submit only after the repository history meets the requirement.

Do not upload secrets, API keys, `.venv`, `logs/predictions.jsonl`, or `chroma_store`. The `.gitignore` excludes these.
