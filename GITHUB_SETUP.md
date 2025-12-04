# How to Push This Project to GitHub

## Step 1: Create a GitHub Repository

1. Go to [GitHub.com](https://github.com) and sign in
2. Click the **+** icon in the top right → **New repository**
3. Name it (e.g., `lung-cancer-detection-backend`)
4. Choose **Public** or **Private**
5. **DO NOT** check "Initialize with README" (we already have one)
6. Click **Create repository**

## Step 2: Open PowerShell in Project Folder

Navigate to your project folder:
```powershell
cd "C:\Users\varsh\Downloads\Lung cancer backend\Lung cancer backend"
```

## Step 3: Initialize Git (if not already done)

```powershell
git init
git branch -M main
```

## Step 4: Add All Files

```powershell
git add .
```

## Step 5: Make Your First Commit

```powershell
git commit -m "Initial commit: Lung cancer detection backend with Flask API and evaluation page"
```

## Step 6: Connect to GitHub

Replace `<your-username>` and `<your-repo-name>` with your actual GitHub username and repository name:

```powershell
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
```

**Example:**
```powershell
git remote add origin https://github.com/varsh/lung-cancer-detection-backend.git
```

## Step 7: Push to GitHub

```powershell
git push -u origin main
```

If prompted for credentials:
- **Username**: Your GitHub username
- **Password**: Use a **Personal Access Token** (not your password)
  - Go to GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)
  - Generate new token with `repo` permissions
  - Copy and paste it as the password

## Step 8: Verify

Go to your GitHub repository page and refresh - you should see all your files!

---

## Troubleshooting

### If you get "remote origin already exists":
```powershell
git remote remove origin
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
```

### If you need to update later:
```powershell
git add .
git commit -m "Your commit message"
git push
```

### To check status:
```powershell
git status
```

