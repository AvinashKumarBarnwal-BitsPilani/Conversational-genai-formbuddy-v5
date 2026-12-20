# Voice recording script (spoken test turns)

Record one clip per line.
- **Length:** 3–8 s each.
- **Room:** quiet, with the phone or laptop mic at normal distance.
- **Format:** any of `.wav`, `.m4a`, `.mp3`.
- **File name:** `<id>.<ext>`, for example `hi01.m4a`.
- **Where:** put the clips in `data/audio/raw/`. That folder is in `.gitignore`, so the clips stay on your laptop.

The reference text for WER is the line exactly as written below, so read it naturally but don't change the words.

## How to record (Windows 11 Sound Recorder, already installed)
1. Press **Start**, type **Sound Recorder**, and open it.
2. Click **⋯ (See more) → Settings**:
   - **Recording format:** *WAV* (best for WER; *M4A* also works)
   - **Audio quality:** *High*
3. Pick your laptop mic or headset in the microphone drop-down at the bottom left.
4. For each line below:
   - press the **red button** or **Ctrl+R**
   - wait about half a second, read the line, wait about half a second
   - press **stop**

   That half-second of silence helps the VAD find where the speech starts and ends.
5. Files save to `Documents\Sound recordings\`. To rename one, right-click it in the app's list and choose **Rename** (for example `hi01`). Or rename them all at the end in File Explorer.
6. Move every clip into this project folder, which is not committed:
   `FormBuddy_V5_MP2\data\audio\raw\`

**Tips:**
- Record a few on a phone too, if you like. Different mics make the evaluation more realistic.
- Re-record a clip if it has a cough or a long false start. One small stumble is fine, because real users stumble too.
- It takes about 15 minutes for all 30 clips.

## English (en01–en10)
| id | Say |
|---|---|
| en01 | What goes in this box? |
| en02 | What should I write in the date field? |
| en03 | Is twenty fifth December two thousand twenty six a valid date for this box? |
| en04 | What do I write in the fax number and phone number boxes? |
| en05 | Can I write my name in small letters here? |
| en06 | Which box is for the signature? |
| en07 | How many pages should I write if I am sending three pages and a cover sheet? |
| en08 | Book a helpdesk slot for twenty eighth December. |
| en09 | Is this form worse than the one I sent before? |
| en10 | Yes, please book it. |

## Hindi (hi01–hi12), Devanagari reference
| id | Say |
|---|---|
| hi01 | इस बॉक्स में क्या लिखना है? |
| hi02 | तारीख वाले खाने में क्या भरना है? |
| hi03 | क्या पच्चीस दिसंबर सही तारीख है? |
| hi04 | फ़ैक्स नंबर कहाँ लिखना है? |
| hi05 | हस्ताक्षर कहाँ करने हैं? |
| hi06 | मुझे यह फ़ॉर्म समझ नहीं आ रहा, मदद कीजिए। |
| hi07 | फ़ोन नंबर में कितने अंक होने चाहिए? |
| hi08 | अट्ठाईस दिसंबर को हेल्पडेस्क का समय बुक कर दो। |
| hi09 | हाँ, बुक कर दीजिए। |
| hi10 | नहीं, रहने दीजिए। |
| hi11 | पहले वाले फ़ॉर्म से यह वाला फ़ॉर्म कैसा है? |
| hi12 | इस फ़ॉर्म में नाम कहाँ लिखना है? |

## Code-mixed Hinglish (cm01–cm08), reference as spoken (Latin + Devanagari mix is OK)
| id | Say |
|---|---|
| cm01 | Yeh DATE wala box mein kya likhna hai? |
| cm02 | FAX NUMBER aur PHONE NUMBER dono mein kya bharna hai? |
| cm03 | Kya main 25/12/2026 likh sakta hoon? |
| cm04 | Signature wala box kahan hai is form mein? |
| cm05 | Mujhe helpdesk slot chahiye Monday ko. |
| cm06 | Is box mein apna naam capital letters mein likhun? |
| cm07 | Previous form se yeh form clear hai ya nahi? |
| cm08 | Haan, confirm kar do booking. |

## Optional: second speaker (accent / bias probe)
If a family member agrees, record en01, en02, hi01, hi02, cm01 and cm02 again, named `s2_<id>`. Tell me only that they gave consent; their name isn't needed.
