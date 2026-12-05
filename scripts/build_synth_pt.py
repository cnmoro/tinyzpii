"""Synthetic PT-BR (and some EN) documents with Brazilian-specific PII formats.

Every value is generated together with its span, so labels are exact. Also
emits hard negatives (prices, law numbers, process counts, generic dates in
prose are still DATE) so the model learns what is *not* PII.

python scripts/build_synth_pt.py 60000 data/unified/synth_pt.jsonl
"""
import json
import random
import string
import sys

R = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 1)

FIRST = """Ana Maria João José Antônio Francisco Carlos Paulo Pedro Lucas Luiz Marcos Luís Gabriel Rafael
Daniel Marcelo Bruno Eduardo Felipe Raimundo Rodrigo Manoel Mateus André Fernando Fábio Leonardo Gustavo
Guilherme Leandro Tiago Anderson Ricardo Márcio Jorge Sebastião Alexandre Roberto Edson Diego Vitor Sérgio
Cláudio Matheus Thiago Geraldo Adriano Luciano Júlio Renato Alex Vinícius Rogério Samuel Ronaldo Mário
Flávio Igor Douglas Davi Juliana Adriana Márcia Fernanda Patrícia Aline Sandra Camila Amanda Bruna
Jéssica Letícia Júlia Luciana Vanessa Mariana Gabriela Vera Vitória Larissa Cláudia Beatriz Rita Luana
Sônia Renata Eliane Josefa Simone Natália Cristina Carla Débora Rosângela Jaqueline Rosa Daniela Aparecida
Marlene Terezinha Raimunda Andréia Fabiana Lúcia Raquel Ângela Rafaela Joana Luzia Elaine Daiane Cícero
Heloísa Valentina Enzo Arthur Bernardo Lorena Isadora Yasmin Kauã Caio Otávio Wellington Wesley Jailson
Creusa Iracema Edivaldo Cleiton Gilberto Valdir Nilson Ivone Zilda Benedita Severino Expedito Kelly""".split()
LAST = """Silva Santos Oliveira Souza Rodrigues Ferreira Alves Pereira Lima Gomes Costa Ribeiro Martins
Carvalho Almeida Lopes Soares Fernandes Vieira Barbosa Rocha Dias Nascimento Andrade Moreira Nunes
Marques Machado Mendes Freitas Cardoso Ramos Gonçalves Santana Teixeira Araújo Moraes Cavalcanti Monteiro
Moura Correia Pinto Batista Campos Castro Barros Farias Melo Rezende Siqueira Tavares Bezerra Medeiros
Fonseca Coelho Brandão Guimarães Queiroz Assis Pacheco Lacerda Magalhães Peixoto Sampaio Prado Xavier
Duarte Aguiar Bittencourt Lins Toledo Vasconcelos Figueiredo Leite Neves Pires Miranda Caldeira Brito
Sales Moro Antunes Bastos Bueno Cunha Dantas Esteves Fontes Garcia Holanda Jardim Lacerda Macedo Novaes""".split()
CONN = ["", "", "", "de ", "da ", "dos ", "das ", "do "]
CITIES = """São Paulo|Rio de Janeiro|Belo Horizonte|Salvador|Fortaleza|Curitiba|Manaus|Recife|Porto Alegre|
Belém|Goiânia|Guarulhos|Campinas|São Luís|Maceió|Natal|Teresina|Campo Grande|João Pessoa|Osasco|
Ribeirão Preto|Uberlândia|Sorocaba|Contagem|Aracaju|Feira de Santana|Cuiabá|Joinville|Londrina|
Juiz de Fora|Niterói|Florianópolis|Vitória|Santos|Maringá|Blumenau|Chapecó|Petrópolis|Caxias do Sul|
Pelotas|Cascavel|Ponta Grossa|Itajaí|Mossoró|Caruaru|Imperatriz|Palmas|Macapá|Boa Vista|Porto Velho|
Rio Branco|Anápolis|Bauru|Jundiaí|Piracicaba|Franca|Lisboa|Porto|Coimbra|Braga""".replace("\n", "").split("|")
UF = "AC AL AP AM BA CE DF ES GO MA MT MS MG PA PB PR PE PI RJ RN RS RO RR SC SP SE TO".split()
STATES = """Acre|Alagoas|Amapá|Amazonas|Bahia|Ceará|Distrito Federal|Espírito Santo|Goiás|Maranhão|
Mato Grosso|Mato Grosso do Sul|Minas Gerais|Pará|Paraíba|Paraná|Pernambuco|Piauí|Rio de Janeiro|
Rio Grande do Norte|Rio Grande do Sul|Rondônia|Roraima|Santa Catarina|São Paulo|Sergipe|Tocantins""".replace("\n", "").split("|")
STREET_T = ["Rua", "Av.", "Avenida", "R.", "Travessa", "Alameda", "Estrada", "Rodovia", "Praça", "Largo"]
STREET_N = """das Flores|Sete de Setembro|XV de Novembro|Brasil|Paulista|Getúlio Vargas|Tiradentes|
Santos Dumont|Dom Pedro II|Marechal Deodoro|São João|Rio Branco|Afonso Pena|Boa Viagem|Ipiranga|
Barão de Mauá|Princesa Isabel|Castro Alves|Rui Barbosa|Duque de Caxias|José Bonifácio|Amazonas|
Independência|da Liberdade|Floriano Peixoto|Benjamin Constant|Visconde de Pirajá|Augusta|Oscar Freire|
Presidente Vargas|dos Andradas|Coronel Fonseca|Padre Anchieta|Treze de Maio|do Comércio""".replace("\n", "").split("|")
BAIRROS = "Centro|Jardim América|Vila Mariana|Copacabana|Boa Vista|Savassi|Batel|Moinhos de Vento|Pituba|Aldeota|Tijuca|Liberdade".split("|")
ORGS = """Banco do Brasil|Itaú Unibanco|Bradesco|Caixa Econômica Federal|Petrobras|Vale S.A.|Magazine Luiza|
Ambev|Natura|Embraer|Localiza|Totvs|Nubank|Banco Inter|Grupo Pão de Açúcar|Lojas Renner|Construtora Horizonte Ltda.|
Padaria Bom Pão ME|Silva & Filhos Comércio Ltda.|Transportadora Rápida Eireli|Clínica Vida Saudável|
Escritório Moraes Advogados|Supermercado Econômico|Tech Solutions Brasil Ltda.|Farmácia Popular Central|
Oliveira Engenharia S/A|Agropecuária Boa Safra|Hospital São Lucas""".replace("\n", "").split("|")
DOMAINS = ["gmail.com", "hotmail.com", "yahoo.com.br", "outlook.com", "uol.com.br", "bol.com.br",
           "terra.com.br", "empresa.com.br", "globo.com", "ig.com.br", "icloud.com", "live.com"]
BANKS = ["Banco do Brasil", "Itaú", "Bradesco", "Caixa", "Santander", "Nubank", "Inter", "Sicoob", "Sicredi", "C6 Bank"]


def strip_acc(s):
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def d(n):
    return "".join(R.choice(string.digits) for _ in range(n))


def cpf():
    n = [R.randint(0, 9) for _ in range(9)]
    for k in (9, 10):
        n.append(sum(n[i] * (k + 1 - i) for i in range(k)) * 10 % 11 % 10)
    s = "".join(map(str, n))
    if R.random() < 0.08:  # invalid checksum: still a CPF-shaped id to the model
        s = s[:-1] + str((int(s[-1]) + 1) % 10)
    return R.choice([f"{s[:3]}.{s[3:6]}.{s[6:9]}-{s[9:]}"] * 3 + [s, f"{s[:9]}-{s[9:]}"])


def cnpj():
    n = [R.randint(0, 9) for _ in range(8)] + [0, 0, 0, 1]
    for w in ([5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2], [6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]):
        r = sum(a * b for a, b in zip(n, w)) % 11
        n.append(0 if r < 2 else 11 - r)
    s = "".join(map(str, n))
    return R.choice([f"{s[:2]}.{s[2:5]}.{s[5:8]}/{s[8:12]}-{s[12:]}"] * 3 + [s])


def rg():
    return R.choice([f"{d(2)}.{d(3)}.{d(3)}-{R.choice(string.digits + 'X')}", d(9), f"{d(1)}.{d(3)}.{d(3)}",
                     f"MG-{d(2)}.{d(3)}.{d(3)}", f"{d(8)}-{d(1)}"])


def phone():
    ddd = R.choice(["11", "21", "31", "41", "51", "61", "71", "81", "85", "92", "19", "47", "48", "62", "27"])
    cel = R.random() < 0.7
    a = ("9" + d(4)) if cel else (R.choice("2345") + d(3))
    b = d(4)
    return R.choice([f"({ddd}) {a}-{b}", f"({ddd}) {a}-{b}", f"+55 {ddd} {a}-{b}", f"+55 ({ddd}) {a}-{b}",
                     f"{ddd} {a}-{b}", f"{ddd}{a}{b}", f"({ddd}){a}-{b}", f"0{ddd} {a} {b}",
                     f"+55{ddd}{a}{b}", f"{a}-{b}"])


def cep():
    return R.choice([f"{d(5)}-{d(3)}", f"{d(5)}-{d(3)}", f"{d(2)}.{d(3)}-{d(3)}", d(8)])


def date():
    dd, mm, yy = R.randint(1, 28), R.randint(1, 12), R.randint(1935, 2025)
    meses = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro",
             "outubro", "novembro", "dezembro"]
    return R.choice([f"{dd:02d}/{mm:02d}/{yy}", f"{dd:02d}/{mm:02d}/{yy}", f"{dd}/{mm}/{yy % 100:02d}",
                     f"{dd} de {meses[mm - 1]} de {yy}", f"{yy}-{mm:02d}-{dd:02d}", f"{dd:02d}.{mm:02d}.{yy}",
                     f"{dd:02d}-{mm:02d}-{yy}", f"{dd} {meses[mm - 1][:3]} {yy}"])


def person():
    n = R.choice(FIRST)
    k = R.choice([1, 1, 2, 2, 2, 3])
    if R.random() < 0.25:
        n += " " + R.choice(FIRST)
    for _ in range(k):
        n += " " + R.choice(CONN) + R.choice(LAST)
    if R.random() < 0.05:
        n = n.upper()
    return n


def first():
    return R.choice(FIRST)


def address():
    s = f"{R.choice(STREET_T)} {R.choice(STREET_N)}"
    r = R.random()
    if r < 0.4:
        s += f", {R.randint(1, 3999)}"
    elif r < 0.6:
        s += f", nº {R.randint(1, 3999)}"
    elif r < 0.75:
        s += f" {R.randint(1, 3999)}"
    if R.random() < 0.25:
        s += R.choice([f", apto {R.randint(11, 1504)}", f", sala {R.randint(1, 900)}", f", casa {R.randint(1, 9)}",
                       f", bloco {R.choice('ABCD')}"])
    return s


def email(name=None):
    base = strip_acc((name or person()).lower()).split()
    u = R.choice([".".join(base[:2]), base[0] + base[-1], base[0] + d(R.randint(1, 4)), base[0][0] + base[-1],
                  base[0] + "_" + base[-1]])
    return u + "@" + R.choice(DOMAINS)


def card():
    n = [R.choice([4, 5])] + [R.randint(0, 9) for _ in range(14)]
    tot = 0
    for i, x in enumerate(reversed(n)):
        if i % 2 == 0:
            x *= 2
            x = x - 9 if x > 9 else x
        tot += x
    n.append((10 - tot % 10) % 10)
    s = "".join(map(str, n))
    return R.choice([" ".join(s[i:i + 4] for i in range(0, 16, 4)), s, "-".join(s[i:i + 4] for i in range(0, 16, 4)),
                     f"**** **** **** {s[-4:]}"])


def plate():
    L = string.ascii_uppercase
    return R.choice([f"{R.choice(L)}{R.choice(L)}{R.choice(L)}{d(1)}{R.choice(L)}{d(2)}",
                     f"{R.choice(L)}{R.choice(L)}{R.choice(L)}-{d(4)}", f"{R.choice(L)}{R.choice(L)}{R.choice(L)}{d(4)}"])


def pix():
    return R.choice([cpf, email, phone, lambda: f"{d(8)}-{d(4)}-4{d(3)}-a{d(3)}-{d(12)}"])()


def agencia():
    return R.choice([d(4), f"{d(4)}-{d(1)}"])


def conta():
    return R.choice([f"{d(5)}-{d(1)}", f"{d(6)}-{R.choice(string.digits + 'X')}", f"{d(8)}-{d(1)}", d(7)])


def ip():
    return ".".join(str(R.randint(1, 254)) for _ in range(4))


def user(name=None):
    base = strip_acc((name or person()).lower()).split()
    return R.choice([base[0] + d(R.randint(2, 4)), base[0] + "_" + base[-1], base[0][0] + base[-1], "@" + base[0] + d(2)])


def password():
    return "".join(R.choice(string.ascii_letters + string.digits + "!@#$%&*") for _ in range(R.randint(8, 14)))


class Doc:
    def __init__(self):
        self.parts, self.spans, self.n = [], [], 0

    def t(self, s):
        self.parts.append(s)
        self.n += len(s)
        return self

    def e(self, s, label):
        self.spans.append([self.n, self.n + len(s), label])
        return self.t(s)

    def out(self, lang="pt"):
        return {"text": "".join(self.parts), "spans": self.spans, "lang": lang, "src": "synth"}


# ---------------------------------------------------------------- templates
def t_cadastro(D):
    p = person()
    D.t(R.choice(["FICHA CADASTRAL\n\n", "Cadastro de Cliente\n", "DADOS PESSOAIS\n", "Formulário de Inscrição\n\n", ""]))
    sep = R.choice([": ", ": ", " - ", ":\t", " "])
    nl = R.choice(["\n", "\n", " | ", "; "])
    fields = [("Nome" + R.choice(["", " completo", " do titular"]), p, "PERSON"),
              ("CPF", cpf(), "ID"), ("RG", rg(), "ID"),
              (R.choice(["Data de nascimento", "Nascimento", "Data de Nasc.", "DN"]), date(), "DATE"),
              (R.choice(["Endereço", "Logradouro", "End."]), address(), "ADDRESS"),
              ("Bairro", R.choice(BAIRROS), None),
              (R.choice(["Cidade", "Município"]), R.choice(CITIES), "LOCATION"),
              (R.choice(["UF", "Estado"]), R.choice(UF + STATES), "LOCATION"),
              ("CEP", cep(), "POSTCODE"),
              (R.choice(["Telefone", "Celular", "Tel.", "Fone", "WhatsApp"]), phone(), "PHONE"),
              (R.choice(["E-mail", "Email", "e-mail"]), email(p), "EMAIL"),
              (R.choice(["Idade", "Idade (anos)"]), str(R.randint(18, 95)), "AGE"),
              (R.choice(["Profissão", "Ocupação"]), R.choice(["Professora", "Engenheiro", "Autônomo", "Analista de Sistemas", "Médica"]), None),
              (R.choice(["Estado civil"]), R.choice(["Solteiro(a)", "Casado(a)", "Divorciado(a)"]), None),
              ("Nome da mãe", person(), "PERSON"),
              ("CNH", d(11), "ID"), (R.choice(["Título de eleitor", "Título eleitoral"]), f"{d(4)} {d(4)} {d(4)}", "ID"),
              (R.choice(["PIS", "PIS/PASEP", "NIS"]), f"{d(3)}.{d(5)}.{d(2)}-{d(1)}", "ID"),
              (R.choice(["Cartão SUS", "CNS"]), f"{d(3)} {d(4)} {d(4)} {d(4)}", "ID"),
              (R.choice(["Placa", "Placa do veículo"]), plate(), "ID"),
              (R.choice(["Usuário", "Login"]), user(p), "USERNAME"),
              ("Senha", password(), "SECRET")]
    R.shuffle(fields)
    fields = fields[:R.randint(4, 12)]
    for k, v, l in fields:
        D.t(k + sep)
        D.e(v, l) if l else D.t(v)
        D.t(nl)


def t_carta(D):
    p, q = person(), person()
    D.t(R.choice(["Prezado(a) ", "Olá, ", "Caro ", "Bom dia, ", "Sr. ", "Sra. ", "Prezada Dra. ", "Oi "]))
    D.e(p if R.random() < 0.5 else p.split()[0], "PERSON").t(R.choice([",\n\n", ",\n", "!\n\n", ", "]))
    opts = [
        lambda: D.t("Informamos que o pagamento referente ao contrato nº ").t(d(6)).t(" no valor de R$ ").t(f"{R.randint(100, 9999)},{d(2)}").t(" foi confirmado em ").e(date(), "DATE").t(". "),
        lambda: D.t("Segue em anexo a documentação solicitada. Qualquer dúvida, ligue para ").e(phone(), "PHONE").t(" ou escreva para ").e(email(q), "EMAIL").t(". "),
        lambda: D.t("Sua consulta foi agendada para o dia ").e(date(), "DATE").t(" às ").t(f"{R.randint(7, 18)}h{R.choice(['00', '30'])}").t(" na unidade da ").e(address(), "ADDRESS").t(", ").e(R.choice(CITIES), "LOCATION").t(". "),
        lambda: D.t("O boleto será enviado para o endereço cadastrado: ").e(address(), "ADDRESS").t(", ").e(R.choice(CITIES), "LOCATION").t("/").e(R.choice(UF), "LOCATION").t(", CEP ").e(cep(), "POSTCODE").t(". "),
        lambda: D.t("Para efetuar o reembolso, precisamos dos dados bancários: banco ").t(R.choice(BANKS)).t(", agência ").e(agencia(), "BANK").t(", conta corrente ").e(conta(), "BANK").t(". "),
        lambda: D.t("Você pode fazer o PIX para a chave ").e(pix(), "ID" if False else "BANK").t(". "),
        lambda: D.t("Conforme a Lei nº ").t(f"{R.randint(1000, 14000)}/{R.randint(1990, 2024)}").t(", seus dados serão tratados com sigilo. "),
        lambda: D.t("Seu cartão final ").e(d(4), "CARD").t(" foi bloqueado preventivamente. "),
        lambda: D.t("Verificamos um acesso a partir do IP ").e(ip(), "NETWORK").t(" em ").e(date(), "DATE").t(". "),
        lambda: D.t("O responsável pelo atendimento será ").e(q, "PERSON").t(", da equipe da ").e(R.choice(ORGS), "ORG").t(". "),
        lambda: D.t("Nosso time está à disposição de segunda a sexta, das 8h às 18h. "),
        lambda: D.t("A ").e(R.choice(ORGS), "ORG").t(", inscrita no CNPJ ").e(cnpj(), "ID").t(", com sede em ").e(R.choice(CITIES), "LOCATION").t(", comunica que "),
    ]
    for f in R.sample(opts, R.randint(2, 5)):
        f()
    D.t(R.choice(["\n\nAtenciosamente,\n", "\n\nAbraços,\n", "\nObrigado,\n", "\n\n--\n"]))
    D.e(q, "PERSON")
    if R.random() < 0.5:
        D.t("\n").e(phone(), "PHONE")


def t_narrativa(D):
    p = person()
    k = R.randint(18, 90)
    f = [
        lambda: D.e(p, "PERSON").t(", ").e(str(k), "AGE").t(R.choice([" anos, ", " anos de idade, "])).t(R.choice(["residente em ", "morador de ", "natural de "])).e(R.choice(CITIES), "LOCATION").t(", "),
        lambda: D.t("portador do CPF ").e(cpf(), "ID").t(" e RG ").e(rg(), "ID").t(", "),
        lambda: D.t("declara para os devidos fins que reside na ").e(address(), "ADDRESS").t(", bairro ").t(R.choice(BAIRROS)).t(". "),
        lambda: D.t("O paciente ").e(p.split()[0], "PERSON").t(" deu entrada no hospital em ").e(date(), "DATE").t(" com queixa de dor abdominal. Prontuário ").e(d(7), "ID").t(". "),
        lambda: D.t("Segundo o boletim de ocorrência, o veículo de placa ").e(plate(), "ID").t(" foi encontrado na ").e(address(), "ADDRESS").t(". "),
        lambda: D.t("A audiência foi marcada para ").e(date(), "DATE").t(". O réu, ").e(person(), "PERSON").t(", foi representado pelo advogado ").e(person(), "PERSON").t(" (OAB/").t(R.choice(UF)).t(" ").e(d(6), "ID").t("). "),
        lambda: D.t("Em 2023, a inflação ficou em ").t(f"{R.randint(3, 9)},{d(1)}%").t(" e o PIB cresceu ").t(f"{R.randint(1, 4)},{d(1)}%").t(". "),
        lambda: D.t("Entre em contato pelo telefone ").e(phone(), "PHONE").t(". "),
        lambda: D.t("O pedido ").t(f"#{d(6)}").t(" contém 3 itens e custa R$ ").t(f"{R.randint(10, 999)},{d(2)}").t(". "),
        lambda: D.t("Ela trabalha na ").e(R.choice(ORGS), "ORG").t(" desde ").t(str(R.randint(1995, 2023))).t(". "),
    ]
    for g in [f[0]] + R.sample(f[1:], R.randint(2, 5)):
        g()


def t_chat(D):
    a, b = first(), first()
    for _ in range(R.randint(3, 7)):
        who = R.choice([a, b])
        D.t(R.choice(["", f"[{R.randint(8, 22)}:{R.randint(10, 59)}] "]))
        D.e(who, "PERSON").t(": ")
        r = R.random()
        if r < 0.2:
            D.t(R.choice(["meu zap é ", "me liga no ", "anota meu número: ", "tel "])).e(phone(), "PHONE")
        elif r < 0.35:
            D.t(R.choice(["manda no meu email ", "meu e-mail: ", "envia pra "])).e(email(), "EMAIL")
        elif r < 0.45:
            D.t("faz o pix pra essa chave ").e(pix(), "BANK")
        elif r < 0.55:
            D.t("meu cpf é ").e(cpf(), "ID")
        elif r < 0.62:
            D.t("moro na ").e(address(), "ADDRESS").t(" perto do mercado")
        else:
            D.t(R.choice(["blz, combinado", "vou ver e te falo", "kkkk sim", "chego às 19h", "ok obrigado!",
                          "quanto custa? 150 reais?", "amanhã dia 12 pode ser?", "tá bom"]))
        D.t("\n")


def t_en(D):
    # light English with BR-style ids too, so formats are not language-locked
    p = person() if R.random() < 0.5 else f"{R.choice(['John', 'Mary', 'James', 'Linda', 'Robert', 'Emily'])} {R.choice(['Smith', 'Johnson', 'Brown', 'Taylor', 'Miller'])}"
    D.t(R.choice(["Customer: ", "Name: ", "Dear ", "Patient "])).e(p, "PERSON").t(R.choice(["\n", ", "]))
    D.t("Phone: ").e(phone(), "PHONE").t(R.choice(["\n", ". "]))
    if R.random() < 0.5:
        D.t("Tax ID (CPF): ").e(cpf(), "ID").t(". ")
    if R.random() < 0.5:
        D.t("Ship to ").e(address(), "ADDRESS").t(", ").e(R.choice(CITIES), "LOCATION").t(" ").e(cep(), "POSTCODE").t(". ")
    D.t(R.choice(["Order total: $129.90.", "Please confirm by Friday.", "Thanks!"]))


def num_phrase_pt():
    n = R.randint
    return R.choice([
        f"R$ {n(1, 999)},{d(2)}", f"R$ {n(1, 99)}.{d(3)},{d(2)}", f"{n(1, 99)},{n(0, 9)}%", f"{n(2, 900)} milhões",
        f"{n(2, 50)} mil pessoas", f"{n(1, 300)} km", f"{n(2, 40)} toneladas", f"às {n(7, 22)}h{R.choice(['', '30', '15'])}",
        f"em {n(1950, 2025)}", f"página {n(1, 400)}", f"artigo {n(1, 250)}", f"Lei nº {n(1000, 14999)}/{n(1990, 2024)}",
        f"ramal {d(4)}", f"sala {n(1, 999)}", f"{n(2, 30)} dias úteis", f"pedido #{d(6)}", f"protocolo {d(10)}",
        f"versão {n(1, 9)}.{n(0, 20)}.{n(0, 9)}", f"{n(1, 9)} de cada 10", f"placar de {n(0, 5)} a {n(0, 5)}",
        f"{n(100, 9999)} unidades", f"código de verificação {d(6)}", f"{n(1, 12)} meses", f"{n(18, 40)}°C",
        f"{n(1, 99)}ª edição", f"nota {n(0, 10)},{n(0, 9)}", f"lote {d(5)}", f"{n(2, 500)} vagas"])


def num_phrase_en():
    n = R.randint
    return R.choice([
        f"${n(1, 999)}.{d(2)}", f"${n(1, 99)},{d(3)}", f"{n(1, 99)}.{n(0, 9)}%", f"{n(2, 900)} million",
        f"{n(2, 50)},000 people", f"{n(1, 300)} miles", f"at {n(1, 12)}:{R.choice(['00', '30', '15'])} pm",
        f"in {n(1950, 2025)}", f"page {n(1, 400)}", f"section {n(1, 99)}.{n(1, 9)}", f"ext. {d(4)}",
        f"room {n(1, 999)}", f"{n(2, 30)} business days", f"order #{d(6)}", f"ticket {d(7)}",
        f"version {n(1, 9)}.{n(0, 20)}.{n(0, 9)}", f"{n(1, 9)} out of 10", f"a {n(0, 5)}-{n(0, 5)} win",
        f"{n(100, 9999)} units", f"Q{n(1, 4)} {n(2015, 2025)}", f"{n(1, 12)} months", f"{n(50, 99)}°F",
        f"verification code {d(6)}", f"batch {d(5)}", f"{n(2, 500)} openings", f"step {n(1, 9)}"])


SUBJ_PT = ["A empresa", "O governo", "O relatório", "A pesquisa", "O time", "A prefeitura", "O mercado", "A loja", "O estudo", "O sistema"]
VERB_PT = ["registrou", "anunciou", "informou", "estimou", "vendeu", "contabilizou", "atingiu", "reduziu para", "prevê", "ofereceu"]
SUBJ_EN = ["The company", "The report", "The survey", "The team", "The city", "Analysts", "The store", "The study", "Our system", "The agency"]
VERB_EN = ["reported", "announced", "estimated", "sold", "recorded", "reached", "cut to", "expects", "offered", "logged"]
ORGS_PUB = ["Universidade Federal de Minas Gerais", "Universidade de São Paulo", "Instituto Butantan", "Fundação Getulio Vargas",
            "Universidade Estadual de Campinas", "Hospital das Clínicas", "Colégio Santo Agostinho"]


def t_neg(D):
    """Number-heavy prose with no (or little) PII."""
    pt = R.random() < 0.6
    S, V, num = (SUBJ_PT, VERB_PT, num_phrase_pt) if pt else (SUBJ_EN, VERB_EN, num_phrase_en)
    for _ in range(R.randint(2, 6)):
        D.t(f"{R.choice(S)} {R.choice(V)} {num()}")
        if R.random() < 0.5:
            D.t((" e " if pt else " and ") + num())
        r = R.random()
        if r < 0.12:
            D.t(", segundo " if pt else ", according to ").e(person(), "PERSON")
        elif r < 0.2 and pt:
            D.t(", conforme pesquisadores da ").e(R.choice(ORGS_PUB), "ORG")
        elif r < 0.26:
            D.t(" - contato: " if pt else " - contact: ").e(email(), "EMAIL")
        D.t(R.choice([". ", ".\n", ". "]))
    return pt


def t_login(D):
    p = person()
    u = strip_acc(p.lower()).split()
    name = R.choice([f"{u[0]}.{u[-1]}", f"{u[0]}.{u[1][0]}.{u[-1]}", f"{u[0][0]}.{u[-1]}", f"svc_{R.choice(['backup', 'deploy', 'etl', 'api'])}",
                     f"{u[0]}_{d(2)}", f"{u[0]}{u[-1][0]}"])
    D.t(R.choice(["Meu login é ", "Usuário: ", "login failed for user ", "O usuário ", "user=", "Username: "]))
    D.e(name, "USERNAME")
    D.t(R.choice([" e esqueci a senha.", " não consegue acessar o sistema.", " from ", ", tentativa bloqueada.", "\n"]))
    if R.random() < 0.5:
        D.e(ip(), "NETWORK")


TEMPLATES = [(t_cadastro, 3), (t_carta, 3), (t_narrativa, 3), (t_chat, 2), (t_en, 1), (t_neg, 3), (t_login, 1)]


def main(n, out):
    fs = [f for f, w in TEMPLATES for _ in range(w)]
    with open(out, "w") as fh:
        for _ in range(n):
            D = Doc()
            f = R.choice(fs)
            r = f(D)
            lang = "en" if f is t_en or (f is t_neg and r is False) else "pt"
            fh.write(json.dumps(D.out(lang), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
