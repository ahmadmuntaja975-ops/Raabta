import csv,random
from pathlib import Path
pairs='''acha achha a6a
achi achhi a6i
nahi nai nhi
mera meraa mra
bohat bohut bht
parcel parsal prcl
rider raidar ridr
delivery delivry dlvry
tracking traking trkng
order ordar ordr
courier curier corier
ghar gher ghr
jaldi jaldy jldi
hai hay hy
mein main mn
kaam kaammm kaammmmmm
payment paymnt pymnt
paise paisay pse
refund refnd rfnd
support suport sprt
product prodct prdkt
quality qualty qlty
reply replai rply
jawab javaab jwb
complaint complain complnt
kharab kharaab khrb
hua howa hwa
gaya gya gyaa
mila milaa mla
kar ker kr
ki kee kiii
pe pay py
ka kaa k
se say sy
bhi bhee b
di dee dii
ko koo kooo
tha thaa th
theek thik thk
kuch kucch kch
abhi abi abhe
do doh 2
aur or aurrr
bhej bhaij bhj
paas pas pss
agent agnt ajent
card kard crd
chat chatt cht
phone fone fon
size saiz siz
rang rung rng
bill bil billl
call kaal cll
box boks bx
tak tk takk
baat bat bt
kapra kaprha kpra
band bund bnd
wali waali wli
par per pr
aik ek 1
din dinn dn
wada waada wda
late lait l8
kam kum kmm
invoice invois invce
kaha kahaa kha
raha rha rhaa
liya lia lya
'''

mapping = {a: (b, c) for a, b, c in map(str.split, pairs.splitlines())}
rng = random.Random(42)
root = Path(__file__).resolve().parent
with (root / 'reviews.csv').open('w', newline='', encoding='utf8') as f:
    writer = csv.writer(f)
    writer.writerow(['family', 'split', 'topic', 'form', 'text'])
    for text in (root / 'originals.txt').read_text(encoding='utf8').splitlines():
        if text.istitle():
            label = text
            ids = list(range(30))
            rng.shuffle(ids)
            i = 0
            continue
        split = 'train' if ids[i] < 18 else 'validation' if ids[i] < 23 else 'test'
        i += 1
        for j, form in enumerate(['original', 'alternate', 'noisy']):
            variant = text if not j else ' '.join(
                mapping.get(x, (x, x))[j-1] for x in text.split())
            if j:
                assert variant != text
            writer.writerow([f'{label[0]}{i:02d}', split, label, form, variant])
