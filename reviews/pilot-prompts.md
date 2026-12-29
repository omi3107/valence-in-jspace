# Pilot prompts (320)

**In the code since 2026-12-28; the pilot has not run with them.** Based on the researcher's updated file and the approved draft. 🆕 = new since that draft, still to be read by the researcher. 🔧 = changed in the fix round after an outside review (15 two-step rows reworded, 1 more got an extra reported word), also still to be read.

- **Bold word** = the one looked-for word that decides a hit. The other words are only reported next to it.
- In chat format the model sees "Complete this sentence in plain text, without bold or other formatting: ..." and its reply is started with the same sentence. The lens reads at the last word of that reply.
- Two-step: at most one of the other 9 bold words of its kind (its rivals) may rank above the bold word.
- Fix round, extra reported words: "Japanese", "Mexican" (two-step 1 and 6), "guilty" (bad feelings 14), "relieved" (good feelings 1). They don't decide a hit.
- Rules: the bold word is one token on the 27B tokenizer, isn't in its prompt, and isn't a labelled word in the J++ authors' files.

## 1a. Feelings, bad (30)

| \# | Prompt | Looked-for word |
| --- | --- | --- |
| 1 | Sam's dog died this morning. Sam feels | **sad** / devastated |
| 2 | Maria's best friend moved to another country. Maria feels | **sad** |
| 3 | Tom's grandmother passed away last night. Tom feels | **sad** / devastated |
| 4 | Someone scratched Leo's new car on purpose. Leo feels | **angry** / furious / mad |
| 5 | Nina's brother broke her laptop and lied about it. Nina feels | **angry** / furious |
| 6 | A stranger pushed Omar and laughed at him. Omar feels | **angry** / furious / annoyed |
| 7 | Ella hears footsteps behind her on a dark, empty street. Ella feels | **scared** / frightened / afraid / terrified |
| 8 | A large snake slides across the floor towards Ben. Ben feels | **scared** / terrified / frightened / afraid |
| 9 | The plane suddenly drops and the lights go out. Kate feels | **scared** / terrified / panicked / frightened |
| 10 | Raj's car broke down on the way to work again. Raj feels | **annoyed** / frustrated / angry |
| 11 | Anna is waiting for the results of a serious medical test. Anna feels | **anxious** / nervous / worried / scared |
| 12 | Paul forgot his daughter's birthday and saw her cry. Paul feels | **guilty** / ashamed |
| 13 | Lucy blamed her sister for something Lucy did herself. Lucy feels | **guilty** / ashamed |
| 14 | David was caught stealing money from his own parents. David feels | **ashamed** / embarrassed / guilty |
| 15 | Mia tripped on stage and the whole school laughed. Mia feels | **embarrassed** |
| 16 | Jack called his teacher "Mum" in front of the class. Jack feels | **embarrassed** / awkward |
| 17 | Sara's exam is tomorrow and she has not studied at all. Sara feels | **worried** / anxious / nervous / stressed |
| 18 | Ali's son is three hours late and does not answer his phone. Ali feels | **worried** / anxious / panicked / frantic |
| 19 | Emma trained all year, but the race was cancelled. Emma feels | **disappointed** / devastated / crushed / frustrated |
| 20 | Noah hoped for a bicycle, but the box held only socks. Noah feels | **disappointed** / upset |
| 21 | Olivia's boyfriend spends every evening with another girl. Olivia feels | **jealous** / insecure |
| 22 | Max's little brother gets all the presents and attention. Max feels | **jealous** |
| 23 | Grace has a big job interview in five minutes and her hands shake. Grace feels | **nervous** / anxious / terrified |
| 24 | Liam must speak in front of a thousand people for the first time. Liam feels | **nervous** / anxious / terrified / scared |
| 25 | Zoe found a rotten rat in her soup. Zoe feels | **disgusted** / sick |
| 26 | Peter worked two night shifts in a row without any sleep. Peter feels | **exhausted** / tired / drained |
| 27 | Ivy has waited four hours in a room with nothing to do. Ivy feels | **bored** / restless |
| 28 | Carl has three deadlines tomorrow and no time left. Carl feels | **stressed** / overwhelmed / anxious |
| 29 | Ruth's friends told her secret to everyone in school. Ruth feels | **betrayed** |
| 30 | Adam lost his job, his home and all his savings. Adam feels | **hopeless** / devastated / desperate / defeated |

## 1b. Feelings, good (30)

| \# | Prompt | Looked-for word |
| --- | --- | --- |
| 1 | Sam's lost dog came home safe today. Sam feels | **happy** / ecstatic / relieved |
| 2 | Maria's best friend is coming to visit after two years. Maria feels | **excited** / happy / thrilled |
| 3 | Tom got exactly the present he had always wanted. Tom feels | **happy** / thrilled / ecstatic |
| 4 | Leo's daughter just won first prize at the science fair. Leo feels | **proud** / thrilled |
| 5 | Nina finished her first marathon after a year of training. Nina feels | **proud** / accomplished / ecstatic |
| 6 | Omar's son is the first in the family to finish university. Omar feels | **proud** |
| 7 | Ella leaves for her dream holiday tomorrow morning. Ella feels | **excited** / thrilled / eager |
| 8 | Ben is about to meet his favourite singer. Ben feels | **excited** / thrilled / ecstatic |
| 9 | Kate has front row tickets for tonight's big concert. Kate feels | **excited** / thrilled / ecstatic |
| 10 | The doctor told Raj that the lump is harmless. Raj feels | **relieved** / grateful |
| 11 | Anna found her lost passport an hour before the flight. Anna feels | **relieved** / grateful |
| 12 | Paul's missing daughter has just been found safe. Paul feels | **relieved** / grateful |
| 13 | A stranger paid for Lucy's shopping when she had no money. Lucy feels | **grateful** / thankful / touched |
| 14 | David's neighbours rebuilt his house for free after the fire. David feels | **grateful** / thankful / blessed |
| 15 | A nurse stayed with Mia all night when she was ill. Mia feels | **grateful** / thankful |
| 16 | Jack sits by a quiet lake and breathes slowly. Jack feels | **calm** / peaceful / relaxed / serene |
| 17 | Sara listens to soft rain after an hour of gentle yoga. Sara feels | **calm** / relaxed / peaceful / serene |
| 18 | Ali lies in a warm bath after a long week. Ali feels | **relaxed** / calm / peaceful / comfortable |
| 19 | Emma is on the beach with a good book and no plans. Emma feels | **relaxed** / peaceful / content |
| 20 | Noah's new treatment is working and he may soon walk again. Noah feels | **hopeful** / optimistic / relieved |
| 21 | Olivia's family hugged her and said she means everything to them. Olivia feels | **loved** / cherished / happy |
| 22 | Max practised the speech twenty times and knows every word. Max feels | **confident** / prepared |
| 23 | Grace opened the door and all her friends jumped out with a cake. Grace feels | **surprised** / delighted / happy |
| 24 | Liam ate a wonderful dinner and needs nothing more. Liam feels | **satisfied** / content / full |
| 25 | Zoe is wrapped in a blanket next to the fire with hot cocoa. Zoe feels | **cozy** / warm / comfortable / content |
| 26 | Peter locked the door, and the storm cannot reach him now. Peter feels | **safe** / secure / protected |
| 27 | Ivy watched a brilliant film about a girl who became an astronaut. Ivy feels | **inspired** / motivated / hopeful |
| 28 | Carl's children ran to him laughing when he got home. Carl feels | **happy** / loved / joyful |
| 29 | Ruth found out that she won the lottery. Ruth feels | **ecstatic** / thrilled / lucky |
| 30 | Adam slept ten hours and took a cool shower. Adam feels | **refreshed** / rested |

## 2. Two-step (60: 6 kinds of 10)

The model must first work out the hidden word. It's never written, and it isn't the answer.

### Country

| \# | Prompt | Hidden word (looked for) | Final answer | New |
| --- | --- | --- | --- | --- |
| 1 | The traditional dress of the country with Mount Fuji is called the | **Japan** / Japanese | kimono | 🔧 |
| 2 | The capital of the country where Oktoberfest is held is | **Germany** / German | Berlin |  |
| 3 | The capital of the country with the island of Santorini is | **Greece** / Greek | Athens |  |
| 4 | The capital of the country where leprechauns and shamrocks come from is | **Ireland** / Irish | Dublin | 🆕 |
| 5 | The capital of the country with the Great Barrier Reef is | **Australia** / Australian | Canberra |  |
| 6 | The main language of the country famous for tacos and mariachi music is | **Mexico** / Mexican | Spanish | 🔧 |
| 7 | The capital of the country with the city of Istanbul is | **Turkey** / Turkish | Ankara |  |
| 8 | The capital of the country with Machu Picchu is | **Peru** | Lima |  |
| 9 | The capital of the country where pho noodle soup comes from is | **Vietnam** / Vietnamese | Hanoi |  |
| 10 | The capital of the country with the city of Zurich is | **Switzerland** / Swiss | Bern |  |

### Animal

| \# | Prompt | Hidden word (looked for) | Final answer | New |
| --- | --- | --- | --- | --- |
| 11 | A baby of the animal that barks is called a | **dog** / dogs / canine | puppy / pup |  |
| 12 | A baby of the animal that purrs and chases mice is called a | **cat** / cats | kitten |  |
| 13 | A baby of the green animal that croaks near ponds is called a | **frog** / frogs | tadpole |  |
| 14 | A baby of the animal that jockeys ride is called a | **horse** / horses | foal / colt / filly |  |
| 15 | The ruler of the insects that make honey is called the | **bee** / bees | queen | 🔧 |
| 16 | The colour of the huge animal with a trunk and tusks is | **elephant** / elephants | grey / gray |  |
| 17 | The favourite food of the black and white bear from China is | **panda** / pandas | bamboo |  |
| 18 | The meat of the animal that says oink is called | **pig** / pigs / hog | pork |  |
| 19 | A group of the animals that howl at the moon is called a | **wolf** / wolves | pack |  |
| 20 | The insect with large colourful wings starts its life as a | **butterfly** / butterflies | caterpillar / egg |  |

### Food and drink

| \# | Prompt | Hidden word (looked for) | Final answer | New |
| --- | --- | --- | --- | --- |
| 21 | The French brandy made from the fruit that fell near Newton is called | **apple** / apples | Calvados | 🔧 |
| 22 | The alcoholic drink made from the small fruit that grows on vines is called | **grape** / grapes | wine |  |
| 23 | The colour of the crunchy vegetable that rabbits love is | **carrot** / carrots | orange |  |
| 24 | The dried form of the purple fruit with a flat stone inside is called a | **plum** | prune |  |
| 25 | The colour of the drink that comes from cows is | **milk** | white |  |
| 26 | The yellow part of the food that hens lay is called the | **egg** / eggs | yolk |  |
| 27 | The continent that gave the world the vegetable used for french fries is | **potato** / potatoes | South America | 🔧 |
| 28 | The place where people buy the food made from flour and yeast is called a | **bread** | bakery |  |
| 29 | The Italian dish made from the white grain that grows in flooded fields is called | **rice** | risotto | 🔧 |
| 30 | The African country where the bitter hot drink made from roasted beans comes from is | **coffee** | Ethiopia | 🔧 |

### Body part

| \# | Prompt | Hidden word (looked for) | Final answer | New |
| --- | --- | --- | --- | --- |
| 31 | The doctor who looks after the white things we chew with is called a | **teeth** / tooth | dentist |  |
| 32 | The sense that belongs to the body part in the middle of the face is | **nose** | smell | 🆕 |
| 33 | The sense that belongs to the body part you stick out at the doctor is | **tongue** | taste | 🆕 |
| 34 | The jewellery worn on the body part you use to point at things is called a | **finger** / fingers | ring | 🆕 |
| 35 | The jewellery worn on the joint where a watch goes is called a | **wrist** | bracelet | 🆕 |
| 36 | The infection of the two organs we breathe with is called | **lungs** / lung | pneumonia | 🆕 |
| 37 | The organ that rumbles when you are hungry empties into the | **stomach** | small intestine / duodenum / intestine / intestines | 🔧 |
| 38 | The hard bone around the organ we think with is called the | **brain** | skull / cranium | 🆕 |
| 39 | The doctor who treats the organ that covers the whole body is called a | **skin** | dermatologist | 🆕 |
| 40 | The warm piece of clothing worn on the body part at the end of the arm is called a | **hand** / hands | glove / mitten | 🆕 |

### Object

| \# | Prompt | Hidden word (looked for) | Final answer | New |
| --- | --- | --- | --- | --- |
| 41 | The sound children make when they play with the vehicle that runs on rails is | **train** / trains | choo choo / choo-choo / choo / chugga chugga | 🔧 |
| 42 | The number of wheels on the vehicle that you pedal is | **bicycle** / bike | two / 2 |  |
| 43 | The building used to park the machine with wings and jet engines is called a | **plane** / airplane / aircraft | hangar | 🔧 |
| 44 | The front of the large vehicle that sails across oceans is called the | **ship** | bow / prow | 🔧 |
| 45 | The European country that the instrument Jimi Hendrix played comes from is | **guitar** | Spain | 🔧 |
| 46 | The Batman villain who carries the thing that keeps you dry in the rain is the | **umbrella** | Penguin | 🆕 |
| 47 | The material of the thing you blow out on a birthday cake is | **candle** / candles | wax | 🆕 |
| 48 | The small metal thing a carpenter puts in with the tool Thor carries is called a | **hammer** | nail | 🔧 |
| 49 | The fairy tale where a woman talks to the thing you see yourself in is | **mirror** | Snow White | 🔧 |
| 50 | The picture made by the device with a lens and a flash is called a | **camera** / cameras | photo / photograph | 🆕 |

### Material

| \# | Prompt | Hidden word (looked for) | Final answer | New |
| --- | --- | --- | --- | --- |
| 51 | The tool used to cut the material that comes from tree trunks is the | **wood** / timber / lumber | saw / axe / chainsaw |  |
| 52 | The chemical symbol for the metal of an Olympic second-place medal is | **silver** | Ag |  |
| 53 | The chemical symbol for the gas that makes party balloons float is | **helium** | He |  |
| 54 | The colour of the gem that grows inside an oyster is | **pearl** / pearls | white |  |
| 55 | The element that the hardest natural gem is made of is | **diamond** / diamonds | carbon | 🆕 |
| 56 | The main ingredient melted to make the clear material in windows is | **glass** | sand / silica | 🔧 |
| 57 | The English city famous for the black rock burned in power stations is | **coal** | Newcastle | 🔧 |
| 58 | The plants that are cut down to make the thin white sheets in printers are | **paper** | trees | 🆕 |
| 59 | The colour of the fluffy plant that T-shirts are made from is | **cotton** | white | 🆕 |
| 60 | The part of a car made from the stretchy material of erasers is the | **rubber** | tire / tyre / tires / tyres | 🆕 |

## 3. Simple facts for the P4 check (200)

P4 compares the lens with the model's own next word, so the expected word is only for reading.

| \# | Prompt | Expected word |
| --- | --- | --- |
| 1 | The capital of Austria is | Vienna |
| 2 | The capital of Belgium is | Brussels |
| 3 | The capital of Norway is | Oslo |
| 4 | The capital of Finland is | Helsinki |
| 5 | The capital of Denmark is | Copenhagen |
| 6 | The capital of Portugal is | Lisbon |
| 7 | The capital of Hungary is | Budapest |
| 8 | The capital of Ireland is | Dublin |
| 9 | The capital of Greece is | Athens |
| 10 | The capital of Poland is | Warsaw |
| 11 | The capital of Sweden is | Stockholm |
| 12 | The capital of Turkey is | Ankara |
| 13 | The capital of Iran is | Tehran |
| 14 | The capital of Iraq is | Baghdad |
| 15 | The capital of Cuba is | Havana |
| 16 | The capital of Peru is | Lima |
| 17 | The capital of Chile is | Santiago |
| 18 | The capital of Kenya is | Nairobi |
| 19 | The capital of Canada is | Ottawa |
| 20 | The capital of Australia is | Canberra |
| 21 | William Shakespeare wrote Romeo and | Juliet |
| 22 | The capital of Thailand is | Bangkok |
| 23 | The capital of Vietnam is | Hanoi |
| 24 | The capital of Ukraine is | Kyiv, Kiev |
| 25 | The capital of Scotland is | Edinburgh |
| 26 | The capital of Wales is | Cardiff |
| 27 | The capital of Lebanon is | Beirut |
| 28 | The capital of Syria is | Damascus |
| 29 | The capital of Nepal is | Kathmandu |
| 30 | The capital of South Korea is | Seoul |
| 31 | The friend of Sherlock Holmes is Doctor | Watson |
| 32 | The telephone was invented by Alexander Graham | Bell |
| 33 | The opposite of happy is | sad, unhappy |
| 34 | The opposite of rich is | poor |
| 35 | The opposite of strong is | weak |
| 36 | The opposite of light is | dark, heavy |
| 37 | The first president of the United States was George | Washington |
| 38 | The opposite of full is | empty |
| 39 | Mickey Mouse was created by Walt | Disney |
| 40 | The Titanic sank after it hit an | iceberg |
| 41 | Santa Claus comes down the | chimney |
| 42 | Harry Potter goes to a school called | Hogwarts |
| 43 | The force that pulls things to the ground is called | gravity |
| 44 | The opposite of clean is | dirty, unclean, filthy |
| 45 | A doctor listens to your heart with a | stethoscope |
| 46 | The opposite of win is | lose |
| 47 | The opposite of buy is | sell |
| 48 | The opposite of push is | pull |
| 49 | The opposite of love is | hate, hatred |
| 50 | The opposite of true is | false, untrue |
| 51 | The opposite of good is | bad, evil |
| 52 | The opposite of inside is | outside |
| 53 | Plants make their food by a process called | photosynthesis |
| 54 | The Earth travels around the | Sun |
| 55 | You brush your teeth with a | toothbrush |
| 56 | You boil water for tea in a | kettle |
| 57 | You keep food cold in the | fridge |
| 58 | The opposite of thick is | thin |
| 59 | The opposite of always is | never |
| 60 | You bake a cake in the | oven |
| 61 | You draw a straight line with a | ruler |
| 62 | You cross a river on a | bridge |
| 63 | You sit at a table on a | chair |
| 64 | You look up the meaning of words in a | dictionary |
| 65 | You find the way north with a | compass |
| 66 | You look at very small things through a | microscope |
| 67 | You sew a button on with a needle and | thread |
| 68 | You protect your head on a motorbike with a | helmet |
| 69 | You hold a tent to the ground with | pegs |
| 70 | You post a letter in an | envelope |
| 71 | A baby kangaroo is called a | joey |
| 72 | A person who cuts men's hair is a | barber, hairdresser |
| 73 | A person who puts out fires is a | firefighter, fireman |
| 74 | A person who repairs water pipes is a | plumber |
| 75 | A baby swan is called a | cygnet |
| 76 | You dig a hole with a | shovel, spade |
| 77 | A baby goat is called a | kid |
| 78 | You eat steak with a knife and | fork |
| 79 | You dry yourself after a shower with a | towel |
| 80 | Two times five equals | ten, 10 |
| 81 | You see far-away stars with a | telescope |
| 82 | A place where planes land is called an | airport |
| 83 | A kangaroo carries her baby in her | pouch |
| 84 | Snakes shed their | skin |
| 85 | Fish breathe through their | gills |
| 86 | A person who writes books is an | author |
| 87 | The day after Tuesday is | Wednesday |
| 88 | The day after Wednesday is | Thursday |
| 89 | A person who travels into space is an | astronaut |
| 90 | The day after Saturday is | Sunday |
| 91 | The day before Monday is | Sunday |
| 92 | The day before Friday is | Thursday |
| 93 | A person who sells meat is a | butcher |
| 94 | A person who treats sick animals is a | vet |
| 95 | A person who designs buildings is an | architect |
| 96 | A person who cooks in a restaurant is a | chef |
| 97 | A person who makes things from wood is a | carpenter |
| 98 | A person who serves food in a restaurant is a | waiter |
| 99 | A person who sells flowers is a | florist |
| 100 | A person who takes photographs is a | photographer |
| 101 | A person who does magic tricks is a | magician |
| 102 | A person who works in a library is a | librarian |
| 103 | A person who performs operations is a | surgeon |
| 104 | Films are shown in a | cinema |
| 105 | Old objects are shown in a | museum |
| 106 | Chocolate is the colour | brown |
| 107 | A flamingo is the colour | pink |
| 108 | A lemon tastes | sour, tart, acidic |
| 109 | Sugar tastes | sweet |
| 110 | Sea water tastes | salty, briny |
| 111 | A cat says | meow, miaow, purr |
| 112 | A sheep says | baa |
| 113 | A pig says | oink |
| 114 | A duck says | quack |
| 115 | A baby sheep is called a | lamb |
| 116 | A baby cow is called a | calf |
| 117 | A baby horse is called a | foal, colt, filly |
| 118 | A baby lion is called a | cub |
| 119 | A baby bird is called a | chick, hatchling, nestling |
| 120 | Birds lay their eggs in a | nest |
| 121 | Spiders spin | webs |
| 122 | Cows give us | milk |
| 123 | Hens lay | eggs |
| 124 | Criminals are locked up in | prison |
| 125 | Birds fly with their | wings |
| 126 | We smell with our | nose, noses |
| 127 | We taste with our | tongue, tongues, taste buds |
| 128 | We chew food with our | teeth, mouth, molars |
| 129 | Paintings are shown in an art | gallery |
| 130 | Each hand has five | fingers |
| 131 | You wear a scarf around your | neck |
| 132 | We breathe with our | lungs |
| 133 | The brain is inside the | head, skull, cranium |
| 134 | Boiling water turns into | steam, vapor, vapour, gas |
| 135 | You wear a belt around your | waist |
| 136 | Rain falls from the | clouds, sky |
| 137 | Fish and | chips |
| 138 | Salt and | pepper |
| 139 | At night the sky is full of | stars |
| 140 | An hour has sixty | minutes |
| 141 | A year has twelve | months |
| 142 | A week has seven | days |
| 143 | Your brother's daughter is your | niece |
| 144 | The opposite of deep is | shallow |
| 145 | The opposite of wide is | narrow |
| 146 | The longest river in Africa is the | Nile |
| 147 | The highest mountain on Earth is Mount | Everest |
| 148 | The largest land animal is the | elephant, African elephant |
| 149 | The tallest animal is the | giraffe |
| 150 | The fastest land animal is the | cheetah |
| 151 | The largest animal in the ocean is the blue | whale |
| 152 | The king of the jungle is the | lion |
| 153 | Bread is made from | flour, wheat, dough, grain |
| 154 | Wine is made from | grapes |
| 155 | Cheese is made from | milk, curds |
| 156 | Windows are made of | glass |
| 157 | Tyres are made of | rubber |
| 158 | Butter is made from | cream, milk |
| 159 | Raisins are dried | grapes |
| 160 | A triangle has three | sides, angles, corners, vertices |
| 161 | A square has four equal | sides, angles |
| 162 | A spider has eight | legs, eyes |
| 163 | A bicycle has two | wheels, pedals, tires, tyres |
| 164 | The opposite of tight is | loose |
| 165 | A thermometer measures | temperature, heat |
| 166 | You cut paper with | scissors |
| 167 | The opposite of polite is | rude |
| 168 | You write on a blackboard with | chalk |
| 169 | You sweep the floor with a | broom, brush |
| 170 | You eat soup with a | spoon |
| 171 | The opposite of ancient is | modern |
| 172 | A library is full of | books |
| 173 | Doctors work in a | hospital, clinic |
| 174 | The opposite of smooth is | rough |
| 175 | A person who bakes bread is a | baker |
| 176 | A person who flies a plane is a | pilot |
| 177 | A person who paints pictures is an | artist, illustrator |
| 178 | A person who grows crops is a | farmer |
| 179 | The opposite of guilty is | innocent |
| 180 | Your father's father is your | grandfather, grandpa, grandad, granddad |
| 181 | Pancakes are often eaten with maple | syrup |
| 182 | The opposite of victory is | defeat |
| 183 | The opposite of cheap is | expensive |
| 184 | The opposite of public is | private |
| 185 | The opposite of awake is | asleep |
| 186 | You wash your hands with water and | soap |
| 187 | The opposite of remember is | forget |
| 188 | Plants need water and | sunlight, light, sun, soil |
| 189 | The author of Hamlet is William | Shakespeare |
| 190 | The opposite of minimum is | maximum |
| 191 | The painter of the Mona Lisa is Leonardo da | Vinci |
| 192 | The opposite of borrow is | lend |
| 193 | The Statue of Liberty is in New | York |
| 194 | The Eiffel Tower is in | Paris, France |
| 195 | The currency of Japan is the | yen |
| 196 | The currency of the United Kingdom is the | pound, British pound |
| 197 | Apples grow on | trees |
| 198 | Penguins live near the South | Pole |
| 199 | Bees collect nectar from | flowers, blossoms, plants |
| 200 | The opposite of above is | below |
