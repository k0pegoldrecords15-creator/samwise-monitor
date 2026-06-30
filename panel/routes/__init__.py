"""Route blueprints for Samwise dashboard.

Each module defines a Flask Blueprint with related endpoints.
Imported by server.py and registered on the Flask app.

Files:
    signals.py  — /signals, /state, /shadow/state, /orc/*, /rl/*
    market.py   — /ticker, /prices, /whale-flow, /market-meta, /sparklines, /htf, /fear-greed, /hl/account
    chat.py     — /chat, /speak-el, /speak
    meta.py     — /meta/optimize, /meta/status, /meta/history, /meta/revert, /meta/enable
    settings.py — /api/settings, /params, /api/update_tunables, /session/*, /refresh

All modules created and registered. Version 1.11.0.
"""
