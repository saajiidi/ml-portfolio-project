@echo off
echo ML Portfolio Project - GitHub Push Script
echo =========================================
echo.

set /p username="Enter your GitHub username: "

echo.
echo Setting up remote repository...
"C:\Program Files\Git\bin\git.exe" remote add origin https://github.com/%username%/ml-portfolio-project.git

echo.
echo Pushing to GitHub...
"C:\Program Files\Git\bin\git.exe" push -u origin main

echo.
echo Done! Your ML portfolio is now live at:
echo https://github.com/%username%/ml-portfolio-project
echo.
pause
