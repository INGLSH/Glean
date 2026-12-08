@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动「朝花夕拾 · 个人知识图谱与 RAG 笔记库」...
python3.13 "%~dp0app.py"
pause
