# AquaTrack (web app, no Android Studio needed)

## Run (VS Code + Command Prompt, Windows)
1. Open this folder in VS Code (File > Open Folder).
2. Open the terminal (Ctrl + `) and run:
       python -m venv venv
       venv\Scripts\activate
       pip install -r requirements.txt
       uvicorn main:app --host 0.0.0.0 --port 8000 --reload
3. Open http://localhost:8000 in Chrome.

## Open on your phone
- Phone and PC on the same Wi-Fi. Find the PC IP with `ipconfig` (IPv4), then open http://<PC-IP>:8000 on the phone.
- Chrome menu > Add to Home screen = it behaves like an installed app.
- If Windows asks, allow Python through the firewall (Private network).
- GPS button needs HTTPS. On plain http just tap the map to mark the location (works everywhere).
  For GPS and a public link, deploy free on Render/Railway, or run: `cloudflared tunnel --url http://localhost:8000`

## Demo logins
Admin       admin@aquatrack.com      / admin123
Authority   authority@aquatrack.com  / auth123
Citizen     user@aquatrack.com       / user123
Plumber     ravi@aquatrack.com       / plumber123   (also suresh@, imran@, manju@aquatrack.com)

## Flow
Citizen reports (photo + GPS) -> AI category + duplicate merge -> public live map
-> Authority marks Verified -> Citizen finds nearby plumbers and books a slot
-> Plumber accepts (status In Progress) -> uploads proof photo + labour/materials
-> bill with 18% GST generated, issue Resolved -> Citizen pays -> printable bill (Print > Save as PDF).

Data is stored in aquatrack.db and photos in /uploads (delete both to reset).
