# GitHub Upload Guide

This file is a simple copy-paste guide for publishing TransitVision on GitHub.

## Step 1 — Install Git

Install Git from the official Git website:

https://git-scm.com/downloads

Verify:

```bash
git --version
```

## Step 2 — Create the GitHub repository

On GitHub:

1. Click **New repository**.
2. Repository name: `TransitVision`
3. Add a short description.
4. Choose **Public** if you want recruiters/teachers to see it.
5. Do **not** create another README, `.gitignore`, or license on GitHub because this project already contains them.
6. Click **Create repository**.

## Step 3 — Open the project folder

Extract the supplied GitHub-ready ZIP.

Open a terminal inside:

```text
TransitVision
```

For example on Windows:

```bash
cd path\to\TransitVision
```

Check the files:

```bash
dir
```

You should see:

```text
README.md
LICENSE
requirements.txt
docs
media
firmware
ml
dashboard
results
```

## Step 4 — Initialize Git

```bash
git init
```

Set your identity if Git asks for it:

```bash
git config --global user.name "YOUR NAME"
git config --global user.email "YOUR EMAIL"
```

## Step 5 — Add everything

```bash
git add .
```

Check what will be committed:

```bash
git status
```

## Step 6 — Create the first commit

```bash
git commit -m "Initial release of TransitVision"
```

## Step 7 — Connect your GitHub repository

Copy the repository URL from GitHub and run:

```bash
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/TransitVision.git
```

Verify:

```bash
git remote -v
```

## Step 8 — Push

```bash
git push -u origin main
```

GitHub may ask you to authenticate. Complete the browser/device authentication or use the authentication method configured for your GitHub account.

## Step 9 — Verify the repository

Refresh the GitHub page.

The repository should show:

- README
- Project architecture
- Hardware/firmware
- ML code
- Trained model
- Dashboard
- Dataset samples
- PPT
- PDF report
- Project images

## Updating the repository later

Whenever you change code:

```bash
git add .
git commit -m "Update firmware and ML pipeline"
git push
```

For a dashboard change:

```bash
git add dashboard/
git commit -m "Update Streamlit dashboard"
git push
```

For a firmware change:

```bash
git add firmware/
git commit -m "Update ESP32 firmware"
git push
```

## If GitHub rejects a large file

GitHub normally rejects individual files larger than 100 MB. This prepared repository keeps the included project assets below that limit.

If you later add a large video/model, do not blindly commit it. Use Git LFS or GitHub Releases where appropriate.

## Recommended first GitHub page

After pushing, make sure the README starts with:

```text
TransitVision 🚨🌐
A Self-Sustainable Multi-Node Hazard Detection System
```

Then add the repository topics:

```text
esp32
iot
disaster-management
machine-learning
streamlit
lora
wireless-sensor-network
edge-ai
environmental-monitoring
```
