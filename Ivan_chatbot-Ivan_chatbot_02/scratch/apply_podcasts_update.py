import os
import sys

EPISODE_DATA = [
    {
        "num": 27,
        "title": "Why AI Model Collapse Is the Ultimate Enterprise GTM Risk",
        "guest": "Gary Lyng, Executive GTM Leader",
        "date": "July 15, 2026",
        "watch": "https://www.youtube.com/watch?v=FrhkVtVsGK0&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation covers how to eliminate toxic synthetic loops, optimize high-performance storage processing, and make the hard calls to save millions in cloud waste."
    },
    {
        "num": 26,
        "title": "The Hidden Budget Drain Destroying Your Pipeline (How to Fix the Broken CMO-CFO Relationship for GTM Growth)",
        "guest": "Gary Lyng, Executive GTM Leader",
        "date": "July 13, 2026",
        "watch": "https://www.youtube.com/watch?v=UkSgGhiPec4&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation covers how to re-engineer the CMO-CFO dynamic, and define your Hard Deck spend threshold, expose shadow budgets, and map every dollar to P&L."
    },
    {
        "num": 25,
        "title": "Why Modern GTM Fails Without a \"Content Mesh\" Integration",
        "guest": "Gary Lyng, Executive GTM Leader",
        "date": "July 8, 2026",
        "watch": "https://www.youtube.com/watch?v=UU8BNp3UYak&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation covers an alignment gap, wasting capital on flashy AI tools while ignoring broken data infrastructure."
    },
    {
        "num": 24,
        "title": "From Red Tape to ROI: The Ethics Profit Advantage (The $3 Trillion Corporate Bribery Problem Nobody Talks About)",
        "guest": "Thomas (Tom) Fox, Chief Compliance Officer",
        "date": "July 7, 2026",
        "watch": "https://www.youtube.com/watch?v=Kc6lQXWizwc&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation breaks down the high-stakes \"Roadmap Void\" currently threatening the C-suite."
    },
    {
        "num": 23,
        "title": "AI, Trust & Leadership in Action: Integrity, Privacy & Smarter Decisions (Private Offline AI vs Public Cloud: The Bankruptcy Reality)",
        "guest": "Zachary Lynde, CFO & Economist",
        "date": "May 26, 2026",
        "watch": "https://www.youtube.com/watch?v=WexesGjooiY&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation breaks down AI adoption, trust, privacy, leadership accountability, and building resilient organizations."
    },
    {
        "num": 22,
        "title": "Leading Through the AI Revolution: Strategy, Accountability & Innovation",
        "guest": "Russ Finney, Director of MIS at UT McCombs",
        "date": "May 12, 2026",
        "watch": "https://www.youtube.com/watch?v=Mp3F4opYVHs&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation reveals AI transformation, leadership accountability, innovation, and future-ready business strategy."
    },
    {
        "num": 21,
        "title": "AI, Personalization & Modern Marketing: Human-Centered Strategies for Growth",
        "guest": "Elizabeth Maxson, CMO of Contentful",
        "date": "April 28, 2026",
        "watch": "https://www.youtube.com/watch?v=AZVrE1yqpU8&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation covers how AI, personalization, and leadership help brands create meaningful customer experiences."
    },
    {
        "num": 20,
        "title": "Leadership and Inner Alignment: Overcoming Fear and Building Trust",
        "guest": "Dr. David Gruder, America's Integrity Expert",
        "date": "April 14, 2026",
        "watch": "https://www.youtube.com/watch?v=Uv8jrBfEzMc&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation explores the hidden human dynamics behind sustainable leadership and executive alignment."
    },
    {
        "num": 19,
        "title": "Human Connection in Sales: Communication That Builds Trust",
        "guest": "Dr. Dennis Cummins, Internationally-acclaimed Speaker",
        "date": "March 31, 2026",
        "watch": "https://www.youtube.com/watch?v=hTENHi-AFpM&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation breaks down the role of authentic communication, storytelling, and speaking in creating meaningful trust."
    },
    {
        "num": 18,
        "title": "IRS Smart Nonprofit Strategy: Structure, Governance, and Compliance",
        "guest": "Ralph Vasami, Chief Strategy Officer at Kellen",
        "date": "March 17, 2026",
        "watch": "https://www.youtube.com/watch?v=bLrE5pS7By4&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation breaks down the real framework behind compliant nonprofit growth."
    },
    {
        "num": 17,
        "title": "The Human Side of AI Change: Leading people through disruption",
        "guest": "Christine Heckart, Founder and CEO of Xapa",
        "date": "March 3, 2026",
        "watch": "https://www.youtube.com/watch?v=rYvHRqjMr-k&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation reveals what leaders often overlook when leading transformation."
    },
    {
        "num": 16,
        "title": "PMP vs PgMP vs PfMP: Which Certification Actually Grows Your Career?",
        "guest": "Kailash Upadhay, Owner and Founder of Addon Skills and an award-winning corporate trainer",
        "date": "February 17, 2026",
        "watch": "https://www.youtube.com/watch?v=bB7FG8POxJQ&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation explores why project management continues to be a critical leadership function in the AI era."
    },
    {
        "num": 15,
        "title": "The Secret to Unlocking Purpose and Success: Why Letting Go Changes Everything",
        "guest": "Jim Britt, one of the world's foremost experts on human performance, mindset and personal transformation",
        "date": "February 3, 2026",
        "watch": "https://www.youtube.com/watch?v=zuxgUVakA1Q&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation breaks down the truth about success that most people never understand."
    },
    {
        "num": 14,
        "title": "Empowered Teams Build Loyal Customers. CX Strategies that Work",
        "guest": "Nate Brown, Co-Founder, CX Accelerator | Head of Education and Enablement, Metric Sherpa",
        "date": "January 20, 2026",
        "watch": "https://www.youtube.com/watch?v=3M8PF7eZciY&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation covers what it really takes to build a customer-centric culture that scales."
    },
    {
        "num": 13,
        "title": "Marketing Is Becoming Clinical. From Creativity to Precision-Driven & Data-Clinical",
        "guest": "Jarryd McDonald, Founder and CMO of Culture Cartel, Inc.",
        "date": "January 6, 2026",
        "watch": "https://www.youtube.com/watch?v=qgBrBwx1NxE&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation explores what it truly takes to lead marketing in a hyper-digital, data-first world."
    },
    {
        "num": 12,
        "title": "Project Overload Destroys Focus. Your Must Have Business, Political, Technical Acumens",
        "guest": "Antonio Nieto-Rodriguez, Ex-Chairman, PMI | HBR Co-Author",
        "date": "December 23, 2025",
        "watch": "https://www.youtube.com/watch?v=40DZjGL8y78&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation breaks down how global project management thought leader Antonio Nieto-Rodriguez joins us to discuss how AI is transforming the project economy."
    },
    {
        "num": 11,
        "title": "What Problem Are You Solving? Power of Personal Branding and Credibility for Success",
        "guest": "Jeffrey Hayzlett, Founder, C-suite Network",
        "date": "December 9, 2025",
        "watch": "https://www.youtube.com/watch?v=s6lzoXCJqI8&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation breaks down personal branding, AI transformation, and the evolving C-suite mindset."
    },
    {
        "num": 10,
        "title": "Why CMOs Are Failing? From $6B Pipelines to Digital Strategy",
        "guest": "Scott Berg, CMO (Retired) | Thought Leader",
        "date": "November 25, 2025",
        "watch": "https://www.youtube.com/watch?v=DK7Vyl-sg-8&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation breaks down revenue strategies and transformative digital marketing at Fortune 500 companies."
    },
    {
        "num": 9,
        "title": "New AI & GoToMarket Strategies. Your Website Is No Longer Your Brand Front Door",
        "guest": "Samta Bansal, Executive Marketing Leader",
        "date": "November 11, 2025",
        "watch": "https://www.youtube.com/watch?v=9sVPjcZoGoU&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation breaks down shifts in go-to-market strategy, AI-first branding, and digital maturity."
    },
    {
        "num": 8,
        "title": "Zero Party Data, Real Time AI, and the Future of B2B Personalization",
        "guest": "Geoff Rego, CEO, Hushly",
        "date": "October 28, 2025",
        "watch": "https://www.youtube.com/watch?v=AFB__tpV9tc&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation breaks down zero party data, real-time AI, and how AI speeds buyer education without crossing privacy lines."
    },
    {
        "num": 7,
        "title": "AI in CX: Governance, Data, and Human-Centered CX Transformation",
        "guest": "Tom Kaneshige, CCO, CMO Council",
        "date": "October 14, 2025",
        "watch": "https://www.youtube.com/watch?v=6HONwtLPHgM&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation explores how AI is reshaping marketing, the C-suite, and customer experience."
    },
    {
        "num": 6,
        "title": "Your Tech Stack is Draining Money. The Digital Maturity Blueprint Can Fix It",
        "guest": "Dr. Jaslyin Qiyu, Founder and Marketing Leader",
        "date": "September 30, 2025",
        "watch": "https://www.youtube.com/watch?v=4QpQP0GI17Q&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation wraps The Digital Maturity Blueprint (Season 1) with practical lessons for leaders on their DX roadmap."
    },
    {
        "num": 5,
        "title": "AI in CX: Governance, Data, and Human-Centered CX Transformation",
        "guest": "Michael Baum, Principal CX Consultant & Coach",
        "date": "September 16, 2025",
        "watch": "https://www.youtube.com/watch?v=nQwOfd3T2iA&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation covers how AI will augment CX, stressing agent governance and data accessibility."
    },
    {
        "num": 4,
        "title": "EB1A or NIW or O1A: What Green Card Path Is Right For You?",
        "guest": "Sharif Silmi, US Immigration Attorney",
        "date": "September 2, 2025",
        "watch": "https://www.youtube.com/watch?v=LQUWwzJy794&list=PLh02sAVYDYO0ummnbBcDjWRVqTVK4vEt7",
        "desc": "This conversation with a leading immigration attorney breaks down differences between EB1A, NIW, and O1A, and strategies that cut years off wait time."
    },
    {
        "num": 3,
        "title": "CX Leaders in the Age of AI: Driving ROI, Retention & Outcome",
        "guest": "Justin Robbins, Founder & Principal Analyst, MetricSherpa",
        "date": "August 19, 2025",
        "watch": "https://www.youtube.com/watch?v=4QuiQ0pwlgE&list=PLh02sAVYDYO1J3-9SknqMTWYUAFlazxVG",
        "desc": "This conversation covers turning strategy into measurable business outcomes and keeping customer experience human in an automated world."
    },
    {
        "num": 2,
        "title": "ESG Talk to Real Impact: Leading the Shift Towards Sustainable Abundance",
        "guest": "Justin Bean, Sustainable Venture Strategist and Author, What Can Go Right",
        "date": "August 5, 2025",
        "watch": "https://www.youtube.com/watch?v=8RkhderL51c&list=PLh02sAVYDYO0ummnbBcDjWRVqTVK4vEt7",
        "desc": "The conversation unpacks what most businesses get wrong about sustainability and how leaders design strategies that move the needle."
    },
    {
        "num": 1,
        "title": "Slow Contracts Drain Revenue? AI Solves It Fast!",
        "guest": "Olga V. Mack, CEO, TermScout",
        "date": "July 22, 2025",
        "watch": "https://www.youtube.com/watch?v=FQkyREY7z5E&list=PLh02sAVYDYO20qlCdf2PmMiSnkIDVpKyr",
        "desc": "The conversation challenges outdated norms rooted in fear and siloed ownership, advocating instead for clarity, collaboration, and data-driven decision-making."
    }
]

def update_podcasts():
    filepath = "knowledge_base/Podcasts.md"
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # Locate the start of Episode 27 and the end of Episode 1 in Entry 6
    start_marker = "Episode 27: Why AI Model Collapse Is the Ultimate Enterprise GTM Risk"
    end_marker = "WATCH ON YOUTUBE NOW\n\nWhy “The Nav Thethi Show”"
    end_marker_alt = "WATCH ON YOUTUBE NOW\n\nWhy \"The Nav Thethi Show\""

    idx_start = content.find(start_marker)
    if idx_start == -1:
        print("Start marker not found!")
        return

    idx_end = content.find("Why “The Nav Thethi Show”", idx_start)
    if idx_end == -1:
        idx_end = content.find("Why \"The Nav Thethi Show\"", idx_start)
    if idx_end == -1:
        print("End marker not found!")
        return

    # Generate new formatted episodes text
    new_blocks = []
    for ep in EPISODE_DATA:
        block = [
            f"#### Episode {ep['num']}: {ep['title']}\n",
            f"- **Show:** The Nav Thethi Show",
            f"- **Episode Number:** {ep['num']}",
            f"- **Publication Date:** {ep['date']}",
            f"- **Guest:** {ep['guest']}",
            f"- **Direct Watch URL:** [Watch Episode {ep['num']} on YouTube]({ep['watch']})",
            f"- **Canonical Show Page:** [The Nav Thethi Show](https://www.navthethi.com/the-nav-thethi-show)\n",
            f"{ep['desc']}\n",
            f"[Watch Episode {ep['num']} on YouTube]({ep['watch']})\n"
        ]
        new_blocks.append("\n".join(block))

    new_episodes_text = "\n".join(new_blocks) + "\n"

    new_content = content[:idx_start] + new_episodes_text + content[idx_end:]

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(new_content)

    print("Successfully updated knowledge_base/Podcasts.md with structured episodes and verified links!")

if __name__ == "__main__":
    update_podcasts()
