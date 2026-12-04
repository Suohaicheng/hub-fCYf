# 第八周作业 Git 提交实操

日期：2026-12-03。使用 Windows PowerShell 和 Git。

## 1. 本次提交目标

- 原项目：`D:\AI_learn\录播课\第八周文本匹配项目`
- 原仓库：`https://github.com/nlp-QnFRw/hub-fCYf`
- 目标目录：`杜云飞/week08`
- 个人 Fork：`https://github.com/dyfsur/hub-fCYf`
- 分支：`duyunfei/week08-text-matching-20261203`
- 基线提交：`27bb56e647b457814f5657be09fdf11ec82eac7f`

本次保留 545 个原始文件，共 18,784,479 字节，排除 536 个文件，另加 README、忽略规则、排除清单和本教程。按作业展示需要，模型权重、索引、缓存、数据集正文、工具备份及日志不上传；代码、报告、配置、指标、图表及错误分析保留。原始目录不做删除。

## 2. 理解提交过程

Fork 是你账号下的仓库副本；clone 是把仓库取到电脑；branch 是独立修改线。`git add` 把指定改动放入暂存区，`git commit` 保存本地版本，`git push` 上传分支。Pull Request 请求原仓库维护者把该分支合并到 main，创建 PR 后还需要维护者审核合并。

## 3. 准备仓库和分支

本机已有 Git 和 Git Credential Manager，未安装 GitHub CLI（gh）。当前账号无原仓库直接写权限，因此使用已存在的个人 Fork。尝试通过 REST API 创建 Fork 时返回 403（令牌无此权限），随后确认个人 Fork 已存在，因此无需重新创建。

为避免下载其他同学的大文件，实际采用按需下载和稀疏检出。以下命令应在新工作目录执行一次；若目录已存在，直接进入已有仓库。

```powershell
git clone --filter=blob:none --no-checkout --single-branch --branch main https://github.com/nlp-QnFRw/hub-fCYf.git week08-submit
Set-Location week08-submit
git sparse-checkout init --cone
git sparse-checkout set 杜云飞/week08
git checkout -b duyunfei/week08-text-matching-20261203
git read-tree -mu HEAD
git remote rename origin upstream
git remote add origin https://github.com/dyfsur/hub-fCYf.git
git config user.name 'Du Yunfei'
git config user.email '20241510009@sspu.edu.cn'
git config core.autocrlf false
git remote -v
```

`upstream` 指向老师的仓库，`origin` 指向个人 Fork。`read-tree -mu HEAD` 在此次不检出克隆后初始化索引和稀疏工作区，确保其他目录不会误记为删除。

## 4. 筛选复制，保留本地原件

本次采用筛选后复制，并逐文件对比 SHA-256。可在仓库根目录使用下面的 PowerShell 代码复现筛选；目标应为新建目录，避免遗留旧文件。

```powershell
$source = 'D:\AI_learn\录播课\第八周文本匹配项目'
$target = Join-Path (Get-Location) '杜云飞\week08'
foreach ($file in Get-ChildItem -LiteralPath $source -Recurse -File -Force) {
    $rel = [IO.Path]::GetRelativePath($source, $file.FullName).Replace('\','/')
    if ($file.Length -gt 100000000) { continue }
    if ($rel -match '(^|/)(\.git|\.codelab|__pycache__|run_logs|index)(/|$)') { continue }
    if ($file.Extension -in '.pt','.safetensors','.npy','.npz','.pkl','.pyc','.db','.log','.pid','.err') { continue }
    if ($file.Name -in 'tokenizer.json','tokenizer_config.json','chat_template.jinja','stdout.txt','stderr.txt') { continue }
    if ($rel -like 'data/*' -and $file.Extension -notin '.md','.csv','.json') { continue }
    if ($rel -match '/triplets/.*\.jsonl$') { continue }
    $dest = Join-Path $target $rel
    New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
    Copy-Item -LiteralPath $file.FullName -Destination $dest
    if ((Get-FileHash -LiteralPath $file.FullName).Hash -ne (Get-FileHash -LiteralPath $dest).Hash) {
        throw "复制校验失败：$rel"
    }
}
```

`[IO.Path]::GetRelativePath` 建议使用 PowerShell 7。本次额外编写 `.gitignore` 防止重新加入已排除的产物，并添加作业 README 和排除清单。Git 不保存空目录。

注意：`.gitignore` 不会移除已经被 Git 跟踪的文件；大文件若已提交到历史中，后续删除也不能使旧提交变小。因此应在首次 add 前完成筛选。

## 5. 检查、提交、推送

```powershell
git add -- 杜云飞/week08
git diff --cached --stat
git diff --cached --name-status
git diff --cached --check
git commit -m 'Add week08 text matching homework with reports and source'
git push -u origin duyunfei/week08-text-matching-20261203
```

检查列表中应只有 `杜云飞/week08/` 的新增文件。不要在包含其他改动的工作区盲目使用 `git add .`。本次对复制文件核验哈希、检查提交范围和文件大小，并扫描常见令牌格式；未重新运行模型训练。

## 6. 创建 Pull Request

本次先尝试已连接的 GitHub 工具及本机令牌调用创建 PR 接口，两者均返回 403（无该接口权限）；随后使用 ego-browser 在已登录的 GitHub 网页完成创建。你自己操作时，可在 GitHub 的 Pull requests → New pull request → compare across forks 中选择：

- base repository：`nlp-QnFRw/hub-fCYf`
- base：`main`
- head repository：`dyfsur/hub-fCYf`
- compare：`duyunfei/week08-text-matching-20261203`

填写标题和说明，检查 Files changed 后点击 Create pull request。若以后安装并登录 GitHub CLI，也可执行：

```powershell
gh pr create --repo nlp-QnFRw/hub-fCYf --base main --head dyfsur:duyunfei/week08-text-matching-20261203 --title '杜云飞：提交第八周文本匹配作业' --body '提交源码、实验报告和结果图表，排除模型权重、数据集及运行缓存。'
```

## 7. 后续修改与常见问题

修改后在同一分支再次 add、commit、push，已有 PR 会自动更新，无需再开一个 PR。`git status` 查看状态，`git log -3 --oneline` 查看最近提交。

推送出现 403 时，检查 origin 是否为你有权限的个人 Fork，以及凭据是否允许该仓库写入。认证使用 Credential Manager 或 `gh auth login`，不要把令牌写入代码、文档或远程 URL。

若推送被拒绝，不要直接 force push；先检查远程分支是否已有他人的修改。PR 创建并不等于 main 已更新，需等待合并。

## 8. 本次实际结果与核验记录

- PR：[第八周文本匹配作业 #146](https://github.com/nlp-QnFRw/hub-fCYf/pull/146)，已创建，等待维护者审核合并。
- 首次作业提交：`c3b31cd25b17003fa2bde921d94490ef85c38f92`。
- 共 549 个新增文件，只涉及 `杜云飞/week08/`，没有修改其他作业。
- 545 个原始文件复制后 SHA-256 一致，另外新增 4 份辅助文件；最大原文件 1,680,131 字节。
- `git status --porcelain` 在提交后无输出，表示工作区干净。
- 原文件使用 Windows CRLF；首次空白检查把 CR 当作尾随空白，使用 `git -c core.whitespace=cr-at-eol diff --cached --check` 后剩余原课程笔记和示例文档的少量尾随空白及末尾空行。为保留原件内容，没有批量改写文件。这些提示不影响 Git 上传。
- 第一次推送在 Credential Manager 认证阶段等待；显式指定 `-c credential.username=dyfsur` 的推送成功。没有在仓库或文档中保存令牌。
- PR 网页实际选择 `nlp-QnFRw:main` ← `dyfsur:duyunfei/week08-text-matching-20261203`，填写中文标题和说明后点击 Create pull request，页面返回 #146 且显示 Open。
- 创建 PR 后，将本节记录同步到同一分支，作为后续一次文档提交；同一 PR 会自动包含更新。

本地实际仓库位于本次 Codex 工作目录的 `work/week08-submit`。教程也已放入仓库的 `杜云飞/week08/GIT_SUBMISSION_GUIDE.md`。核心操作顺序是：**建分支 → 筛选复制 → add → 检查 → commit → push → 创建 PR**。
