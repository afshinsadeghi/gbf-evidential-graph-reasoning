import unicodedata

def formatString(value, allow_unicode=False):
    value = str(value)
    if allow_unicode:
        value = unicodedata.normalize('NFKC', value)
    else:
        value = unicodedata.normalize('NFKD', value).encode('ascii', 'ignore').decode('ascii')
    return(value)

print(formatString("123Rise â€“ Tower & Troe's Mechâ€“"))

a= "Broadcaster and conspiracy theorist Alex Jones said it was a âform of psychosisâ like the Sandy Hook massacre â were staged.On December 14, 2012, 20 children and six adults were killed by 20-year-old Adam Lanza in Sandy Hook Elementary School in Newtown, Connecticut.Jones, who founded InfoWars.com and hosted a three-hour news-talk radio program which he said was carried on more than 160 stations, had repeatedly suggested in the past that the Sandy Hook shooting was a âgiant hoaxâ families.âAnd I, myself, have almost had like a form of psychosis back in the past where I basically thought everything was staged, even though Iâve now learned a lot of times things arenât staged,âSo I think as a pundit, someone giving an opinion, that, you know, my opinions have been wrong, but they were never wrong consciously to hurt people.âtrauma of the media and the corporations lying so muchâkind of like a child whose parents lie to them over and over again.âSo long before these lawsuits I said that in the past I thought everything was a conspiracy and I would kind of get into that mass group think of the communities that were out saying that,âAnd so now I see that itâs more in the middleâ¦ so thatâs where I stand.âa severe degree of mental stress and anguishâhigh degree of psychological painâ coverage of the shooting, in addition to past and future damage their reputations may suffer.âDefendantsâ defamatory publications were designed to harm the Plaintiffsâ reputation and subject the Plaintiffs to public contempt, disgrace, ridicule, or attack,âDefendants acted with actual malice. Defendantsâ defamatory statements were knowingly false or made with reckless disregard for the truth or falsity of the statements at the time the statements were made.âchief amplifier for a group that has worked in concert to create and propagate loathsome, false narratives about the Sandy Hook shootings and its victims, and promote their harassment and abuse.âWeâve clearly got people where itâs actors playing different parts of different people,âIâve looked at it and undoubtedly thereâs a cover-up, thereâs actors, theyâre manipulating, theyâve been caught lying and they were pre-planning before it and rolled out with it.âall out of context,ât âeven what I said or my intent.â including The Alex Jones Channel , which had 2.4 million subscribers and videos that had been viewed over 1.5 billion time"
b = formatString(a)
print(a)
print("corrected text:")
print(b)