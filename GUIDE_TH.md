# คู่มือใช้งาน HaloVideoStudio

สร้างวิดีโอพร้อมเสียงสเตอริโอจากข้อความหรือจากภาพ ด้วยโมเดล MiniMax-H3 ที่ทำงานในเครื่อง Mac (Apple Silicon) ทั้งหมด

> **ข้อควรระวังเรื่องสัญญาอนุญาต:** MiniMax-H3 ใช้ได้ทั่วโลก **ยกเว้นสหภาพยุโรป สหราชอาณาจักร เกาหลีใต้ และสหรัฐอเมริกา** และห้ามใช้หรือ "แสดง" ตัวโมเดลหรือผลลัพธ์นอกพื้นที่ที่อนุญาต อ่าน `NOTICE` และสัญญาอนุญาตต้นฉบับก่อนติดตั้งโมเดล

## ติดตั้ง

1. `brew install uv ffmpeg`
2. ดับเบิลคลิก **`Setup HaloVideoStudio.command`** (หรือ `./install.sh --models`) จะสร้างสภาพแวดล้อม Python 3.11 และถามก่อนดาวน์โหลดโมเดลราว 47 GB (หยุดแล้วรันใหม่ได้ ระบบโหลดต่อให้)
3. เปิดโปรแกรม: ดับเบิลคลิก **`Start HaloVideoStudio.command`** แล้วเปิด <http://127.0.0.1:8096>

## ใช้งาน

- เขียนคำบรรยายภาพเป็น **ภาษาอังกฤษ** (โมเดลไม่เข้าใจ prompt ภาษาไทย) ระบุสิ่งที่เห็น การเคลื่อนไหว กล้อง และแสง เช่น `A red fox runs through fresh snow at sunrise, handheld camera, soft golden light`
- เลือกขนาด ความยาว (1–15 วินาที) และ steps (ค่าเริ่มต้น 12) ใส่รูปแรก/รูปสุดท้ายได้ถ้าอยากทำวิดีโอจากภาพ
- เวลาที่วัดบน M5 48 GB: 352p ยาว 2 วินาที ≈ 1.4 นาที · 352p ยาว 5 วินาที ≈ 3.2 นาที · 352p ยาว 15 วินาที ≈ 13.4 นาที
- ใช้ RAM 22–31 GiB ต่อครั้ง ปิดโมเดลใหญ่ตัวอื่นก่อน (ตั้ง `VIDEOSTUDIO_BIG_PORTS=8085,8080` ให้โปรแกรมเตือน/ปฏิเสธงานถ้าพอร์ตเหล่านั้นยังเปิดอยู่)

```bash
python3 videostudio.py gen "a red fox runs through snow" --res 352p --seconds 2 --no-wait
python3 videostudio.py wait <id>
python3 videostudio.py i2v "she turns and smiles" --first-frame photo.png
```
