# Hotel Management System

A Python program that runs a small pretend hotel for a day through a hotel API.
It decides what to do on its own: guests book, arrive, leave and send messages.

## What it does
- Assigns every arriving guest a free, clean room that suits their booking and comment
  (room size, floor limits, step-free guests on floor 1)
- Sends the 2 cleaners to the most urgent rooms first, never into an occupied room
- Sends the repair person to broken rooms, most urgent first
- Replies to every guest message with the right topics, and escalates refunds and safety issues
  (it never promises money back)
- Reads the mid-day notice and puts affected rooms on hold

## How to run
1. Install Python 3 (no extra packages needed).
2. Create a `.env` file next to `hotel_manager.py` with your key:
   `HOTEL_KEY=your_key_here`
3. Start the day on the interview page, then run:
   `python hotel_manager.py`

An AI service can optionally help read comments and messages. Set `ANTHROPIC_API_KEY`
in `.env` to turn it on. Without it, the program uses plain rules.

## Logs
- `run_log.txt` records every decision and the reason for it
- `notices.txt` records notices from the hotel
- `samples.json` saves the first API responses

## Known weakness
In my final run, the program only read the room number written in a notice and did not
understand phrases like "the rooms above and below on every floor". That is the first thing
I would fix.
