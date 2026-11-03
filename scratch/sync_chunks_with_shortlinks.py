import asyncio
import asyncpg
import os
import csv
import json

async def main():
    raw_url = os.getenv('DATABASE_URL', 'postgresql://ai_engine:ai_engine_pass@postgres:5432/ai_engine_db')
    db_url = raw_url.replace('postgresql+asyncpg://', 'postgresql://')
    conn = await asyncpg.connect(db_url)
    
    with open('scratch/added_shortlinks_report.csv', encoding='utf-8') as f:
        records = list(csv.DictReader(f))
        
    print(f"Total shortlinks to sync with database: {len(records)}")
    
    updated_chunks = 0
    for r in records:
        actual = r['actual_link'].strip()
        short = r['short_link'].strip()
        
        if 'youtube.com' in actual.lower() or 'youtu.be' in actual.lower():
            continue
            
        topic_str = f"Topic Link: [{short}]({short})"
        
        rows = await conn.fetch(
            "SELECT id, content, metadata FROM document_chunks WHERE content LIKE $1 AND content NOT LIKE $2;",
            f"%{actual}%", f"%{short}%"
        )
        for row in rows:
            chunk_id = row['id']
            content = row['content']
            meta = row['metadata']
            
            if f"Source URL: {actual}" in content:
                new_content = content.replace(f"Source URL: {actual}", f"Source URL: {actual}\n{topic_str}")
            else:
                new_content = content + f"\n\n{topic_str}"
                
            if isinstance(meta, str):
                meta = json.loads(meta)
            if meta is None:
                meta = {}
            meta['topic_link'] = short
            
            await conn.execute(
                "UPDATE document_chunks SET content = $1, metadata = $2 WHERE id = $3;",
                new_content, json.dumps(meta), chunk_id
            )
            updated_chunks += 1
            
    print(f"Successfully updated {updated_chunks} document_chunks in PostgreSQL with new shortlinks!")
    await conn.close()

if __name__ == '__main__':
    asyncio.run(main())
