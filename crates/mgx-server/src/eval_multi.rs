//! Pure-Rust Multilingual Fact Extraction, Categorization & JSON Output Benchmark
//! across English (EN), Spanish (ES), Ukrainian (UK), and Russian (RU).
//! Zero Python! Runs the exact same DFlash-2 + ZE/MZE + SuffixDrafter loop as `mgx serve`.

use anyhow::Result;
use mgx_core::chat::{render_chat_prompt, ChatMessage, ReasoningEffort, StreamSegmentParser, TOK_EOS, TOK_EOT};
use std::sync::Arc;
use std::time::Instant;
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

use crate::backend::{MgxEngine, DFLASH_BLOCK_SIZE, DFLASH_NUM_SLOTS};
use crate::gaad::{GaaDRuntime, VocabBytes};
use crate::sampling::{
    build_hybrid_tree, chain_thresh_for_mode, collect_rejected_branch, exp_race_draw,
    peek_block1_leaf15, sample_from_dist, target_dist_gaad, verify_linear_ze, verify_ze_tree16,
    verify_ze_tree32, verify_ze_tree64, AdaptiveZe, GaaDStepCtx, HybridTree, SampleParams,
    SpecGovernor, SpecMode, Tree32Policy, TreeCostTracker, XorShift64,
};
use crate::suffix::{linear_draft_tree16, SuffixDrafterV5};
use serde_json::{json, Value};

pub struct MultiTask {
    pub id: &'static str,
    pub lang: &'static str,
    pub prompt: String,
    pub required_facts: Vec<&'static str>,
    pub response_format: Value,
}

fn repeat_context(intro: &str, filler: &str, reps: usize, tail: &str) -> String {
    let mut s = String::with_capacity(intro.len() + filler.len() * reps + tail.len() + 64);
    s.push_str(intro);
    for i in 1..=reps {
        s.push_str(&format!("\n[Log Entry #{i:02}] "));
        s.push_str(filler);
    }
    s.push_str(tail);
    s
}

pub fn build_multilingual_tasks() -> Vec<MultiTask> {
    vec![
        // ==================== ENGLISH (EN) ====================
        MultiTask {
            id: "en_facts_json",
            lang: "EN",
            prompt: concat!(
                "Extract all key facts from the raw report below and return ONLY valid JSON with schema:\n",
                "{\"company\": string, \"quarter\": string, \"revenue_usd_m\": number, \"incidents\": [{\"id\": string, \"city\": string, \"date\": string, \"impact_usd\": number, \"quote\": string}]}.\n\n",
                "RAW TEXT:\n",
                "Northwind Grid Corp released its Q3 2026 operational brief on October 14, 2026. ",
                "Quarterly revenue reached 412.5 million USD across European and North American hubs. ",
                "Two field incidents were recorded during the period. First, ticket INC-4821 in Rotterdam on 2026-08-09 ",
                "caused an unplanned transformer outage costing 185000 USD; the site lead noted: \"secondary busbar relay tripped during peak harbor load\". ",
                "Second, ticket INC-5104 in Denver on 2026-09-22 delayed battery commissioning with an estimated impact of 94200 USD; ",
                "the inspector wrote: \"inverter firmware mismatch halted automated grid sync\"."
            ).to_string(),
            required_facts: vec!["Northwind", "412.5", "INC-4821", "Rotterdam", "185000", "INC-5104", "Denver", "94200"],
            response_format: json!({"type":"json_schema","json_schema":{"name":"en_facts","strict":true,"schema":{"type":"object","properties":{"company":{"type":"string"},"quarter":{"type":"string"},"revenue_usd_m":{"type":"number"},"incidents":{"type":"array","items":{"type":"object","properties":{"id":{"type":"string"},"city":{"type":"string"},"date":{"type":"string"},"impact_usd":{"type":"number"},"quote":{"type":"string"}},"required":["id","city","date","impact_usd","quote"]}}},"required":["company","quarter","revenue_usd_m","incidents"]}}}),
        },
        MultiTask {
            id: "en_classify_json",
            lang: "EN",
            prompt: concat!(
                "Categorize each raw support message below and return ONLY valid JSON array of objects:\n",
                "[{\"ticket_id\": string, \"category\": \"billing\"|\"outage\"|\"security\"|\"shipping\", \"priority\": \"low\"|\"medium\"|\"high\", \"quote\": string}].\n\n",
                "MESSAGES:\n",
                "1) [T-901] Our warehouse in Austin never received pallet #88412 scheduled for Tuesday morning; tracking still shows Memphis hub.\n",
                "2) [T-902] Urgent: unauthorized SSH login attempt detected from 203.0.113.77 against production bastion host at 02:14 UTC.\n",
                "3) [T-903] Invoice INV-7741 charged us twice for the September enterprise seats ($4,200 duplicate charge).\n",
                "4) [T-904] All API endpoints in eu-central-1 are returning HTTP 503 since 11:05 UTC affecting checkout.\n",
                "5) [T-905] Please update the billing contact email on account AC-319 to finance@helios.example before next month's cycle."
            ).to_string(),
            required_facts: vec!["T-901", "shipping", "T-902", "security", "T-903", "billing", "T-904", "outage", "T-905"],
            response_format: json!({"type":"json_schema","json_schema":{"name":"en_classify","strict":true,"schema":{"type":"array","items":{"type":"object","properties":{"ticket_id":{"type":"string"},"category":{"type":"string","enum":["billing","outage","security","shipping"]},"priority":{"type":"string","enum":["low","medium","high"]},"quote":{"type":"string"}},"required":["ticket_id","category","priority","quote"]}}}}),
        },
        MultiTask {
            id: "en_long_doc_json",
            lang: "EN",
            prompt: repeat_context(
                concat!(
                    "Read the full operational audit log below and extract ONLY the anomalies and contractual penalties into valid JSON:\n",
                    "{\"auditor\": string, \"contract_ref\": string, \"total_penalty_usd\": number, \"anomalies\": [{\"entry\": string, \"facility\": string, \"metric\": string, \"value\": string}]}.\n\n",
                    "AUDIT HEADER: Lead Auditor Helena Vance, Contract Ref CTR-2026-8840, Facility Network Atlantic-East.\n"
                ),
                "Routine hourly telemetry check nominal: coolant temperature 21.4C, line voltage 230.1V, packet loss 0.00%, diesel reserve 98%, badge access logs verified with zero exceptions.",
                24,
                concat!(
                    "\n[Log Entry #25 - ANOMALY] Facility Frankfurt-West reported fiber latency spike of 148.6 ms during failover window; SLA penalty 32500 USD triggered.\n",
                    "[Log Entry #26 - ANOMALY] Facility Dublin-North reported UPS bank B discharge to 41% under grid sag; SLA penalty 19000 USD triggered.\n",
                    "AUDIT SUMMARY: Combined contractual penalties equal 51500 USD payable under CTR-2026-8840."
                ),
            ),
            required_facts: vec!["Helena Vance", "CTR-2026-8840", "51500", "Frankfurt-West", "148.6", "Dublin-North", "41%"],
            response_format: json!({"type":"json_schema","json_schema":{"name":"en_long_doc","strict":true,"schema":{"type":"object","properties":{"auditor":{"type":"string"},"contract_ref":{"type":"string"},"total_penalty_usd":{"type":"number"},"anomalies":{"type":"array","items":{"type":"object","properties":{"entry":{"type":"string"},"facility":{"type":"string"},"metric":{"type":"string"},"value":{"type":"string"}},"required":["entry","facility","metric","value"]}}},"required":["auditor","contract_ref","total_penalty_usd","anomalies"]}}}),
        },

        // ==================== SPANISH (ES) ====================
        MultiTask {
            id: "es_facts_json",
            lang: "ES",
            prompt: concat!(
                "Extrae todos los hechos clave del texto sin procesar y devuelve SOLO JSON válido con el esquema:\n",
                "{\"empresa\": string, \"ciudad_sede\": string, \"ingresos_eur_m\": number, \"proyectos\": [{\"codigo\": string, \"ubicacion\": string, \"fecha\": string, \"inversion_eur\": number, \"cita\": string}]}.\n\n",
                "TEXTO:\n",
                "La compañía Solaria Ibérica S.A., con sede en Zaragoza, publicó el 19 de noviembre de 2026 sus resultados anuales ",
                "con ingresos totales de 286.4 millones de euros. Durante el ejercicio aprobó dos proyectos estratégicos. ",
                "El primero, código PRJ-ES-301 en Málaga con fecha de inicio 2026-04-15, cuenta con una inversión de 1420000 euros; ",
                "la directora técnica afirmó: \"la subestación fotovoltaica reducirá pérdidas de red en un doce por ciento\". ",
                "El segundo, código PRJ-ES-418 en Bilbao con fecha 2026-07-03, asignó 890000 euros; ",
                "el informe municipal señaló: \"almacenamiento térmico conectado directamente al puerto industrial\"."
            ).to_string(),
            required_facts: vec!["Solaria", "Zaragoza", "286.4", "PRJ-ES-301", "1420000", "PRJ-ES-418", "Bilbao", "890000"],
            response_format: json!({"type":"json_schema","json_schema":{"name":"es_facts","strict":true,"schema":{"type":"object","properties":{"empresa":{"type":"string"},"ciudad_sede":{"type":"string"},"ingresos_eur_m":{"type":"number"},"proyectos":{"type":"array","items":{"type":"object","properties":{"codigo":{"type":"string"},"ubicacion":{"type":"string"},"fecha":{"type":"string"},"inversion_eur":{"type":"number"},"cita":{"type":"string"}},"required":["codigo","ubicacion","fecha","inversion_eur","cita"]}}},"required":["empresa","ciudad_sede","ingresos_eur_m","proyectos"]}}}),
        },
        MultiTask {
            id: "es_classify_json",
            lang: "ES",
            prompt: concat!(
                "Clasifica cada mensaje de clientes en español y devuelve SOLO un arreglo JSON válido:\n",
                "[{\"id\": string, \"categoria\": \"facturacion\"|\"envio\"|\"averia\"|\"seguridad\", \"urgencia\": \"baja\"|\"media\"|\"alta\", \"cita\": string}].\n\n",
                "MENSAJES:\n",
                "1) [ES-101] Mi pedido PED-4490 nunca llegó a Valencia y el transportista marcó entregado por error.\n",
                "2) [ES-102] Detectamos múltiples intentos de acceso no autorizado a la cuenta bancaria corporativa desde una IP extranjera.\n",
                "3) [ES-103] La factura FAC-9921 incluye un recargo duplicado de 315 euros que no corresponde al plan contratado.\n",
                "4) [ES-104] El servicio de fibra óptica en nuestra oficina de Sevilla está completamente caído desde las 08:30.\n",
                "5) [ES-105] Quisiera solicitar una copia en PDF de la factura de octubre para contabilidad."
            ).to_string(),
            required_facts: vec!["ES-101", "envio", "ES-102", "seguridad", "ES-103", "facturacion", "ES-104", "averia", "ES-105"],
            response_format: json!({"type":"json_schema","json_schema":{"name":"es_classify","strict":true,"schema":{"type":"array","items":{"type":"object","properties":{"id":{"type":"string"},"categoria":{"type":"string","enum":["facturacion","envio","averia","seguridad"]},"urgencia":{"type":"string","enum":["baja","media","alta"]},"cita":{"type":"string"}},"required":["id","categoria","urgencia","cita"]}}}}),
        },
        MultiTask {
            id: "es_long_doc_json",
            lang: "ES",
            prompt: repeat_context(
                concat!(
                    "Lee el registro operativo completo en español y extrae SOLO las incidencias críticas en JSON válido:\n",
                    "{\"responsable\": string, \"expediente\": string, \"coste_total_eur\": number, \"incidencias\": [{\"registro\": string, \"planta\": string, \"detalle\": string, \"coste_eur\": number}]}.\n\n",
                    "CABECERA: Responsable Carmen Morales, Expediente EXP-2026-712, Red Logística Mediterráneo.\n"
                ),
                "Control rutinario de almacén sin novedades: temperatura cámara fría 4.2C, humedad relativa 52%, flota de reparto operativa al 100%, escáneres de aduana sincronizados correctamente.",
                22,
                concat!(
                    "\n[Log Entry #23 - INCIDENCIA] Planta Tarragona-Sur sufrió fallo en compresor criogénico durante 4 horas con coste estimado de 27400 euros.\n",
                    "[Log Entry #24 - INCIDENCIA] Planta Alicante-Puerto registró bloqueo en cinta de clasificación automática con coste de 15600 euros.\n",
                    "RESUMEN: El coste total de incidencias del expediente EXP-2026-712 asciende a 43000 euros."
                ),
            ),
            required_facts: vec!["Carmen Morales", "EXP-2026-712", "43000", "Tarragona", "27400", "Alicante", "15600"],
            response_format: json!({"type":"json_schema","json_schema":{"name":"es_long_doc","strict":true,"schema":{"type":"object","properties":{"responsable":{"type":"string"},"expediente":{"type":"string"},"coste_total_eur":{"type":"number"},"incidencias":{"type":"array","items":{"type":"object","properties":{"registro":{"type":"string"},"planta":{"type":"string"},"detalle":{"type":"string"},"coste_eur":{"type":"number"}},"required":["registro","planta","detalle","coste_eur"]}}},"required":["responsable","expediente","coste_total_eur","incidencias"]}}}),
        },

        // ==================== UKRAINIAN (UK) ====================
        MultiTask {
            id: "uk_facts_json",
            lang: "UK",
            prompt: concat!(
                "Витягни всі ключові факти з наведеного тексту українською мовою та поверни ТІЛЬКИ валідний JSON за схемою:\n",
                "{\"organization\": string, \"report_date\": string, \"budget_uah_m\": number, \"events\": [{\"code\": string, \"city\": string, \"date\": string, \"amount_uah\": number, \"quote\": string}]}.\n\n",
                "ТЕКСТ:\n",
                "Компанія «ДніпроЕнергоМережі» оприлюднила звіт від 2026-10-28 із загальним бюджетом модернізації 645.8 млн грн. ",
                "У межах програми зафіксовано два ключові етапи. По-перше, об'єкт UKR-701 у місті Львів станом на 2026-06-12 ",
                "отримав фінансування 2150000 грн; головний інженер зазначив: \"встановлено новий автотрансформатор резервного живлення\". ",
                "По-друге, об'єкт UKR-845 у місті Одеса станом на 2026-09-05 отримав 1380000 грн; ",
                "у протоколі вказано: \"підключено систему телеметрії високовольтної підстанції\"."
            ).to_string(),
            required_facts: vec!["645.8", "UKR-701", "Львів", "2150000", "UKR-845", "Одеса", "1380000"],
            response_format: json!({"type":"json_schema","json_schema":{"name":"uk_facts","strict":true,"schema":{"type":"object","properties":{"organization":{"type":"string"},"report_date":{"type":"string"},"budget_uah_m":{"type":"number"},"events":{"type":"array","items":{"type":"object","properties":{"code":{"type":"string"},"city":{"type":"string"},"date":{"type":"string"},"amount_uah":{"type":"number"},"quote":{"type":"string"}},"required":["code","city","date","amount_uah","quote"]}}},"required":["organization","report_date","budget_uah_m","events"]}}}),
        },
        MultiTask {
            id: "uk_classify_json",
            lang: "UK",
            prompt: concat!(
                "Класифікуй кожне звернення українською мовою та поверни ТІЛЬКИ валідний JSON-масив:\n",
                "[{\"id\": string, \"category\": \"billing\"|\"delivery\"|\"outage\"|\"security\", \"urgency\": \"low\"|\"medium\"|\"high\", \"city\": string, \"quote\": string}].\n\n",
                "ЗВЕРНЕННЯ:\n",
                "1) [UA-201] Посилка NP-5581 досі не прибула у Харків, статус у трекінгу не змінюється три дні.\n",
                "2) [UA-202] Терміново: зафіксовано підозрілий вхід до адмінпанелі у Київ з невідомого пристрою.\n",
                "3) [UA-203] За рахунком INV-309 у Дніпро списали оплату двічі — 8400 грн зайвого списання.\n",
                "4) [UA-204] У місті Вінниця повністю відсутній зв'язок на базовій станції з 07:40 ранку.\n",
                "5) [UA-205] Надішліть, будь ласка, акт звірки за вересень для офісу у Полтава."
            ).to_string(),
            required_facts: vec!["UA-201", "delivery", "Харків", "UA-202", "security", "UA-203", "billing", "UA-204", "outage", "UA-205"],
            response_format: json!({"type":"json_schema","json_schema":{"name":"uk_classify","strict":true,"schema":{"type":"array","items":{"type":"object","properties":{"id":{"type":"string"},"category":{"type":"string","enum":["billing","delivery","outage","security"]},"urgency":{"type":"string","enum":["low","medium","high"]},"city":{"type":"string"},"quote":{"type":"string"}},"required":["id","category","urgency","city","quote"]}}}}),
        },
        MultiTask {
            id: "uk_long_doc_json",
            lang: "UK",
            prompt: repeat_context(
                concat!(
                    "Прочитай повний журнал технічного аудиту українською мовою та витягни ТІЛЬКИ критичні відхилення у валідний JSON:\n",
                    "{\"auditor\": string, \"doc_id\": string, \"total_cost_uah\": number, \"issues\": [{\"entry\": string, \"site\": string, \"cost_uah\": number, \"summary\": string}]}.\n\n",
                    "ЗАГОЛОВОК: Аудитор Олександр Коваленко, Документ AUD-UA-904, Регіон Захід-Центр.\n"
                ),
                "Планова перевірка вузла зв'язку в нормі: напруга живлення 48.1В, температура шафи 23.0C, втрати пакетів 0.00%, резервні батареї заряджені на 99%, журнал доступу без порушень.",
                20,
                concat!(
                    "\n[Log Entry #21 - КРИТИЧНО] Вузол Тернопіль-2 зафіксував пошкодження оптичної муфти; вартість відновлення 145000 грн.\n",
                    "[Log Entry #22 - КРИТИЧНО] Вузол Черкаси-Центр зафіксував перегрів інвертора до 78C; вартість заміни 89000 грн.\n",
                    "ПІДСУМОК: Загальна сума відновлення за документом AUD-UA-904 становить 234000 грн."
                ),
            ),
            required_facts: vec!["Коваленко", "AUD-UA-904", "234000", "Тернопіль", "145000", "Черкаси", "89000"],
            response_format: json!({"type":"json_schema","json_schema":{"name":"uk_long_doc","strict":true,"schema":{"type":"object","properties":{"auditor":{"type":"string"},"doc_id":{"type":"string"},"total_cost_uah":{"type":"number"},"issues":{"type":"array","items":{"type":"object","properties":{"entry":{"type":"string"},"site":{"type":"string"},"cost_uah":{"type":"number"},"summary":{"type":"string"}},"required":["entry","site","cost_uah","summary"]}}},"required":["auditor","doc_id","total_cost_uah","issues"]}}}),
        },

        // ==================== RUSSIAN (RU) ====================
        MultiTask {
            id: "ru_facts_json",
            lang: "RU",
            prompt: concat!(
                "Извлеки все ключевые факты из текста ниже и верни ТОЛЬКО валидный JSON по схеме:\n",
                "{\"company\": string, \"report_date\": string, \"revenue_rub_m\": number, \"deals\": [{\"code\": string, \"city\": string, \"date\": string, \"amount_rub\": number, \"quote\": string}]}.\n\n",
                "ТЕКСТ:\n",
                "Компания «БалтТрансЛогистика» опубликовала отчёт от 2026-11-03 с квартальной выручкой 918.2 млн рублей. ",
                "За период заключены два крупных контракта. Первый, код RU-612 в городе Казань от 2026-07-19, ",
                "оценён в 4750000 рублей; руководитель проекта отметил: \"автоматизированная сортировка ускорила отгрузку на тридцать процентов\". ",
                "Второй, код RU-789 в городе Самара от 2026-09-11, составил 3120000 рублей; ",
                "в отчёте указано: \"холодильный терминал интегрирован с системой контроля маршрутов\"."
            ).to_string(),
            required_facts: vec!["918.2", "RU-612", "Казань", "4750000", "RU-789", "Самара", "3120000"],
            response_format: json!({"type":"json_schema","json_schema":{"name":"ru_facts","strict":true,"schema":{"type":"object","properties":{"company":{"type":"string"},"report_date":{"type":"string"},"revenue_rub_m":{"type":"number"},"deals":{"type":"array","items":{"type":"object","properties":{"code":{"type":"string"},"city":{"type":"string"},"date":{"type":"string"},"amount_rub":{"type":"number"},"quote":{"type":"string"}},"required":["code","city","date","amount_rub","quote"]}}},"required":["company","report_date","revenue_rub_m","deals"]}}}),
        },
        MultiTask {
            id: "ru_classify_json",
            lang: "RU",
            prompt: concat!(
                "Классифицируй каждое обращение на русском языке и верни ТОЛЬКО валидный JSON-массив:\n",
                "[{\"id\": string, \"category\": \"billing\"|\"delivery\"|\"outage\"|\"security\", \"severity\": \"low\"|\"medium\"|\"high\", \"order_id\": string, \"quote\": string}].\n\n",
                "ОБРАЩЕНИЯ:\n",
                "1) [RU-301] Заказ ORD-8812 застрял на складе в Екатеринбурге уже четыре дня, курьер не назначен.\n",
                "2) [RU-302] Критично: обнаружена попытка подбора паролей к API-ключу аккаунта ORD-0001 с внешнего сервера.\n",
                "3) [RU-303] По заказу ORD-4520 с карты дважды списали 12900 рублей за один и тот же тариф.\n",
                "4) [RU-304] Платёжный шлюз для заказов серии ORD-9900 возвращает ошибку 502 последние 20 минут.\n",
                "5) [RU-305] Просьба прислать закрывающие документы по заказу ORD-7715 за прошлый месяц."
            ).to_string(),
            required_facts: vec!["RU-301", "delivery", "ORD-8812", "RU-302", "security", "RU-303", "billing", "ORD-4520", "RU-304", "outage", "RU-305"],
            response_format: json!({"type":"json_schema","json_schema":{"name":"ru_classify","strict":true,"schema":{"type":"array","items":{"type":"object","properties":{"id":{"type":"string"},"category":{"type":"string","enum":["billing","delivery","outage","security"]},"severity":{"type":"string","enum":["low","medium","high"]},"order_id":{"type":"string"},"quote":{"type":"string"}},"required":["id","category","severity","order_id","quote"]}}}}),
        },
        MultiTask {
            id: "ru_long_doc_json",
            lang: "RU",
            prompt: repeat_context(
                concat!(
                    "Прочитай полный журнал аудита на русском языке и извлеки ТОЛЬКО критические инциденты в валидный JSON:\n",
                    "{\"auditor\": string, \"audit_id\": string, \"total_loss_rub\": number, \"incidents\": [{\"entry\": string, \"hub\": string, \"loss_rub\": number, \"reason\": string}]}.\n\n",
                    "ШАПКА: Аудитор Дмитрий Соколов, Отчёт AUD-RU-551, Сеть дата-центров Волга-Урал.\n"
                ),
                "Плановый мониторинг стойки в норме: температура воздуха 22.1C, питание 229.8В, потери пакетов 0.00%, резерв ДГУ 97%, доступ в зал без нарушений.",
                20,
                concat!(
                    "\n[Log Entry #21 - ИНЦИДЕНТ] Хаб Новосибирск-1 зафиксировал отказ оптического трансивера на магистрали; ущерб 310000 рублей.\n",
                    "[Log Entry #22 - ИНЦИДЕНТ] Хаб Пермь-Восток зафиксировал сбой контроллера охлаждения; ущерб 185000 рублей.\n",
                    "ИТОГ: Суммарный ущерб по отчёту AUD-RU-551 составил 495000 рублей."
                ),
            ),
            required_facts: vec!["Соколов", "AUD-RU-551", "495000", "Новосибирск", "310000", "Пермь", "185000"],
            response_format: json!({"type":"json_schema","json_schema":{"name":"ru_long_doc","strict":true,"schema":{"type":"object","properties":{"auditor":{"type":"string"},"audit_id":{"type":"string"},"total_loss_rub":{"type":"number"},"incidents":{"type":"array","items":{"type":"object","properties":{"entry":{"type":"string"},"hub":{"type":"string"},"loss_rub":{"type":"number"},"reason":{"type":"string"}},"required":["entry","hub","loss_rub","reason"]}}},"required":["auditor","audit_id","total_loss_rub","incidents"]}}}),
        },
    ]
}

fn extract_json_str(raw: &str) -> &str {
    let s = raw.trim();
    if let Some(start) = s.find("```json") {
        let after = &s[start + 7..];
        if let Some(end) = after.find("```") {
            return after[..end].trim();
        }
    }
    if let Some(start) = s.find("```") {
        let after = &s[start + 3..];
        if let Some(end) = after.find("```") {
            return after[..end].trim();
        }
    }
    // Find outermost {...} or [...]
    let first_obj = s.find('{');
    let first_arr = s.find('[');
    match (first_obj, first_arr) {
        (Some(oi), Some(ai)) if ai < oi => {
            if let Some(ej) = s.rfind(']') {
                return &s[ai..=ej];
            }
        }
        (Some(oi), _) => {
            if let Some(ej) = s.rfind('}') {
                return &s[oi..=ej];
            }
        }
        (None, Some(ai)) => {
            if let Some(ej) = s.rfind(']') {
                return &s[ai..=ej];
            }
        }
        _ => {}
    }
    s
}

#[allow(clippy::too_many_arguments)]
pub fn run_eval_multi(
    eng: &mut MgxEngine,
    tok: &Arc<Tokenizer>,
    effort: ReasoningEffort,
    no_think: bool,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    seed: u64,
    spec_mode: SpecMode,
    burst_edit: bool,
    use_gaad: bool,
    max_tokens: usize,
) -> Result<()> {
    let tasks = build_multilingual_tasks();
    let sp = SampleParams {
        temperature,
        top_p,
        top_k,
        seed,
    };

    let mut suffix_drafter = SuffixDrafterV5::new(tok.clone());
    let vocab = use_gaad.then(|| Arc::new(VocabBytes::from_tokenizer(tok)));
    let mut total_prompt_toks = 0usize;
    let mut total_prefill_s = 0.0f64;
    let mut total_gen_toks = 0usize;
    let mut total_decode_s = 0.0f64;
    let mut total_steps = 0usize;
    let mut total_suffix_steps = 0usize;
    let mut total_wide32_steps = 0usize;
    let mut total_tree32_steps = 0usize;
    let mut total_chain2_steps = 0usize;
    let mut total_chain2_hit16 = 0usize;
    let mut total_chain2_extra = 0usize;
    let chain_thresh = chain_thresh_for_mode(spec_mode);
    let mut total_draft_ms = 0.0f64;
    let mut total_verify_ms = 0.0f64;
    let mut total_ctx_ms = 0.0f64;
    let mut json_valid_cnt = 0usize;
    let mut passed_cnt = 0usize;

    let mut lang_stats: std::collections::BTreeMap<&'static str, (usize, usize, usize, f64, usize)> =
        Default::default();

    for (ti, task) in tasks.iter().enumerate() {
        eng.reset();
        let prompt = render_chat_prompt(
            &[ChatMessage {
                role: "user".into(),
                content: task.prompt.clone(),
                reasoning_content: None,
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
            }],
            effort,
            no_think,
        );
        let ids: Vec<u32> = tok
            .encode(prompt.as_str(), &EncodeOptions::no_specials())
            .wait()
            .map_err(|e| anyhow::anyhow!("encode: {e}"))?[0]
            .ids()
            .to_vec();
        let prompt_n = ids.len();
        suffix_drafter.on_prefill(prompt_n);
        let mut history = ids.clone();

        let tp0 = Instant::now();
        let first = if eng.has_dflash2() {
            eng.prefill_with_dflash(&ids)?
        } else {
            eng.forward(&ids)?
        };
        let prefill_s = tp0.elapsed().as_secs_f64();

        let mut rng = XorShift64::new(seed.wrapping_add(ti as u64 * 9973));
        let mut gaad = if let Some(ref v) = vocab {
            GaaDRuntime::from_response_format(&task.response_format, tok.clone(), v.clone(), no_think)
        } else {
            None
        };
        let p0 = target_dist_gaad(
            &first[first.len() - 1],
            temperature,
            top_k,
            top_p,
            gaad.as_ref().and_then(|g| g.active.then_some((g, &g.state))),
        );
        let mut anchor = if spec_mode != SpecMode::Linear && temperature > 1e-5 {
            exp_race_draw(&p0, seed, eng.pos).0
        } else {
            sample_from_dist(&p0, rng.next_f32())
        };

        let mut parser = StreamSegmentParser::new(no_think);
        let mut content_out = String::new();
        let mut decoder = tok.decode_stream(Vec::new(), DecodeOptions::keep_specials());
        macro_rules! emit_tok {
            ($tid:expr) => {{
                let tid: u32 = $tid;
                if tid == TOK_EOS || tid == TOK_EOT {
                    true
                } else {
                    match decoder.step(&[tid]) {
                        Ok(Some(piece)) => {
                            let d = parser.push(tid, &piece);
                            if let Some(ref mut g) = gaad {
                                g.on_committed_token(tid, parser.in_user_content());
                            }
                            if !d.content.is_empty() {
                                content_out.push_str(&d.content);
                            }
                        }
                        Ok(None) => {
                            if let Some(ref mut g) = gaad {
                                if parser.in_user_content() {
                                    g.on_committed_token(tid, true);
                                }
                            }
                        }
                        Err(_) => {}
                    }
                    false
                }
            }};
        }

        let mut n_gen = 0usize;
        let mut n_steps = 0usize;
        let mut suf_steps = 0usize;
        let mut w32_steps = 0usize;
        let mut t32_steps = 0usize;
        let mut c2_steps = 0usize;
        let mut draft_ms = 0.0f64;
        let mut verify_ms = 0.0f64;
        let mut ctx_ms = 0.0f64;

        let td0 = Instant::now();
        if !eng.has_dflash2() {
            while n_gen < max_tokens {
                if emit_tok!(anchor) {
                    break;
                }
                n_gen += 1;
                history.push(anchor);
                let step = eng.forward(&[anchor])?;
                let pd = target_dist_gaad(
                    &step[0],
                    temperature,
                    top_k,
                    top_p,
                    gaad.as_ref().and_then(|g| g.active.then_some((g, &g.state))),
                );
                anchor = sample_from_dist(&pd, rng.next_f32());
                n_steps += 1;
            }
        } else {
            let mut gov = SpecGovernor::default();
            let mut adaptive = (spec_mode == SpecMode::TreeZe && temperature > 1e-5)
                .then(AdaptiveZe::new);
            let mut cost_tracker = TreeCostTracker::new(eng.is_nvfp4());
            let mut stopped = emit_tok!(anchor);
            if !stopped {
                n_gen += 1;
            }
            while !stopped && n_gen < max_tokens && eng.pos + DFLASH_BLOCK_SIZE < eng.max_ctx {
                let round = Instant::now();
                let gaad_step = gaad.as_ref().map(|rt| GaaDStepCtx {
                    rt,
                    gate: parser.user_gate(),
                });
                let gaad_has_forced = gaad.as_ref().is_some_and(|g| {
                    g.active && g.schema.strict_compact && !g.forced_chain_from(&g.state).is_empty()
                });

                let wide64_enabled = match std::env::var("MGX_WIDE64").ok().as_deref() {
                    Some("1") | Some("true") => true,
                    Some("0") | Some("false") => false,
                    _ => spec_mode == SpecMode::TreeZe,
                };
                if burst_edit
                    && wide64_enabled
                    && !gaad_has_forced
                    && (temperature <= 1e-5 || spec_mode != SpecMode::Linear)
                    && cfg!(not(feature = "metal"))
                    && eng.is_nvfp4()
                    && eng.pos + 64 < eng.max_ctx
                {
                    if let Some(draft63) = suffix_drafter.draft_wide64(&history, anchor) {
                        let block_start = eng.pos;
                        let mut blk64 = [0u32; 64];
                        blk64[0] = anchor;
                        blk64[1..].copy_from_slice(&draft63);
                        let tv = Instant::now();
                        let v_out = eng.forward_linear64(&blk64)?;
                        verify_ms += tv.elapsed().as_secs_f64() * 1e3;
                        let (acc_toks, bonus_tok) = verify_linear_ze(
                            &draft63,
                            &v_out,
                            block_start,
                            &sp,
                            spec_mode == SpecMode::TreeMze,
                            gaad_step.as_ref(),
                        );
                        let tc = Instant::now();
                        eng.commit_verified_dflash(block_start, acc_toks.len() + 1)?;
                        ctx_ms += tc.elapsed().as_secs_f64() * 1e3;
                        suffix_drafter.on_accept(acc_toks.len(), bonus_tok);
                        history.push(anchor);
                        history.extend_from_slice(&acc_toks);
                        if acc_toks.len() + 3 <= draft63.len() {
                            suffix_drafter.observe_rejected(&history, &draft63[acc_toks.len()..]);
                        }
                        if adaptive.is_none() {
                            gov.observe_draft(acc_toks.len() + 1);
                        }
                        n_steps += 1;
                        suf_steps += 1;
                        w32_steps += 1;
                        for &tid in &acc_toks {
                            if n_gen >= max_tokens || emit_tok!(tid) {
                                stopped = true;
                                break;
                            }
                            n_gen += 1;
                        }
                        if !stopped && n_gen < max_tokens {
                            if emit_tok!(bonus_tok) {
                                stopped = true;
                            } else {
                                n_gen += 1;
                                anchor = bonus_tok;
                            }
                        }
                        continue;
                    }
                }

                if burst_edit
                    && !gaad_has_forced
                    && (temperature <= 1e-5 || spec_mode != SpecMode::Linear)
                    && eng.pos + 32 < eng.max_ctx
                {
                    if let Some(draft31) = suffix_drafter.draft_wide(&history, anchor) {
                        let block_start = eng.pos;
                        let mut blk32 = [0u32; 32];
                        blk32[0] = anchor;
                        blk32[1..].copy_from_slice(&draft31);
                        let tv = Instant::now();
                        let v_out = eng.forward_linear32(&blk32)?;
                        verify_ms += tv.elapsed().as_secs_f64() * 1e3;
                        let (acc_toks, bonus_tok) = verify_linear_ze(
                            &draft31,
                            &v_out,
                            block_start,
                            &sp,
                            spec_mode == SpecMode::TreeMze,
                            gaad_step.as_ref(),
                        );
                        let tc = Instant::now();
                        eng.commit_verified_dflash(block_start, acc_toks.len() + 1)?;
                        ctx_ms += tc.elapsed().as_secs_f64() * 1e3;
                        suffix_drafter.on_accept(acc_toks.len(), bonus_tok);
                        history.push(anchor);
                        history.extend_from_slice(&acc_toks);
                        if acc_toks.len() + 3 <= draft31.len() {
                            suffix_drafter.observe_rejected(&history, &draft31[acc_toks.len()..]);
                        }
                        if adaptive.is_none() {
                            gov.observe_draft(acc_toks.len() + 1);
                        }
                        n_steps += 1;
                        suf_steps += 1;
                        w32_steps += 1;
                        for &tid in &acc_toks {
                            if n_gen >= max_tokens || emit_tok!(tid) {
                                stopped = true;
                                break;
                            }
                            n_gen += 1;
                        }
                        if !stopped && n_gen < max_tokens {
                            if emit_tok!(bonus_tok) {
                                stopped = true;
                            } else {
                                n_gen += 1;
                                anchor = bonus_tok;
                            }
                        }
                        continue;
                    }
                }

                let mut used_suffix = false;
                let mut draft_ids = [0u32; DFLASH_NUM_SLOTS];
                if burst_edit
                    && !gaad_has_forced
                    && (temperature <= 1e-5 || spec_mode != SpecMode::Linear)
                {
                    if let Some(m) = suffix_drafter.draft_high_conf(&history, anchor) {
                        draft_ids = m;
                        used_suffix = true;
                    }
                }

                if !used_suffix
                    && !gaad_has_forced
                    && !adaptive
                        .as_ref()
                        .map_or_else(|| gov.should_draft(), |p| p.should_draft())
                {
                    let block_start = eng.pos;
                    let tv = Instant::now();
                    let step = eng.forward(&[anchor])?;
                    verify_ms += tv.elapsed().as_secs_f64() * 1e3;
                    let tc = Instant::now();
                    eng.commit_dflash_context(1, block_start)?;
                    ctx_ms += tc.elapsed().as_secs_f64() * 1e3;
                    history.push(anchor);
                    let pd = target_dist_gaad(
                        &step[0],
                        temperature,
                        top_k,
                        top_p,
                        gaad.as_ref().and_then(|g| g.active.then_some((g, &g.state))),
                    );
                    let next_tok = if spec_mode != SpecMode::Linear && temperature > 1e-5 {
                        exp_race_draw(&pd, seed, block_start).0
                    } else {
                        sample_from_dist(&pd, rng.next_f32())
                    };
                    n_steps += 1;
                    if let Some(p) = &mut adaptive {
                        p.observe_single(round.elapsed().as_micros() as f64);
                    }
                    if emit_tok!(next_tok) {
                        stopped = true;
                    } else {
                        n_gen += 1;
                        anchor = next_tok;
                    }
                    continue;
                }

                let dr_opt = if !used_suffix {
                    let mut uniforms = [0.0f32; DFLASH_NUM_SLOTS];
                    for u in &mut uniforms {
                        *u = rng.next_f32();
                    }
                    let td = Instant::now();
                    let dr = eng.draft_block(anchor, temperature, &uniforms)?;
                    draft_ms += td.elapsed().as_secs_f64() * 1e3;
                    Some(dr)
                } else {
                    suf_steps += 1;
                    None
                };

                let block_start = eng.pos;
                let can_use_32 = eng.pos + 32 < eng.max_ctx;
                let can_use_64 = cfg!(not(feature = "metal")) && eng.is_nvfp4() && eng.pos + 64 < eng.max_ctx;
                let mut used_chain2 = false;
                let hybrid_tree = if used_suffix {
                    HybridTree::Tree16(linear_draft_tree16(anchor, &draft_ids))
                } else {
                    let dr = dr_opt.as_ref().unwrap();
                    let ranking = if let Some(policy) = &mut adaptive {
                        let r = policy.pick_ranking(&history);
                        policy.record_candidates(history.len(), anchor, dr, block_start, &sp);
                        r
                    } else {
                        (0.36, 1.0, 0.0)
                    };
                    let mut dr2_holder = None;
                    if can_use_32
                        && cost_tracker.policy != Tree32Policy::Off
                        && chain_thresh < 0.999
                    {
                        if let Some((leaf15_tok, _log_reach15, log_q15, trunk16)) = peek_block1_leaf15(
                            anchor,
                            dr,
                            gaad_step.as_ref(),
                            block_start,
                            temperature,
                            seed,
                            ranking,
                        ) {
                            let q_prod15 = log_q15.exp();
                            let suf_already_covers = burst_edit
                                && suffix_drafter
                                    .query_continuation(&history, &trunk16, 6, 15)
                                    .is_some_and(|(_, cont)| cont.len() >= 10);
                            if q_prod15 >= chain_thresh && !suf_already_covers {
                                let mut uniforms2 = [0.0f32; DFLASH_NUM_SLOTS];
                                for u in &mut uniforms2 {
                                    *u = rng.next_f32();
                                }
                                let td2 = Instant::now();
                                let dr2 = eng.draft_block_chained(
                                    leaf15_tok,
                                    block_start,
                                    temperature,
                                    &uniforms2,
                                )?;
                                draft_ms += td2.elapsed().as_secs_f64() * 1e3;
                                dr2_holder = Some((leaf15_tok, dr2));
                                used_chain2 = true;
                                c2_steps += 1;
                            }
                        }
                    }
                    let dr2_arg = dr2_holder.as_ref().map(|(tok, d)| (*tok, d));
                    let sd_arg = if burst_edit { Some(&mut suffix_drafter) } else { None };
                    build_hybrid_tree(
                        anchor,
                        dr,
                        dr2_arg,
                        &history,
                        sd_arg,
                        gaad_step.as_ref(),
                        block_start,
                        temperature,
                        seed,
                        ranking,
                        &cost_tracker,
                        can_use_32,
                        can_use_64,
                    )
                };

                let (acc_path, acc_toks, bonus_tok, used_tree32, rej_seq) = match hybrid_tree {
                    HybridTree::Tree16(tree) => {
                        let tv = Instant::now();
                        let v_out = eng.forward_tree16(&tree.tokens, &tree.depths, &tree.masks)?;
                        verify_ms += tv.elapsed().as_secs_f64() * 1e3;
                        let (p, a, b) = verify_ze_tree16(
                            &tree,
                            &v_out,
                            block_start,
                            &sp,
                            spec_mode == SpecMode::TreeMze,
                            gaad_step.as_ref(),
                        );
                        let rej = if burst_edit {
                            collect_rejected_branch(&tree.tokens, &tree.children, &p)
                        } else {
                            Default::default()
                        };
                        let mut p64 = smallvec::SmallVec::<[usize; 64]>::new();
                        p64.extend_from_slice(&p);
                        let mut a64 = smallvec::SmallVec::<[u32; 64]>::new();
                        a64.extend_from_slice(&a);
                        (p64, a64, b, false, rej)
                    }
                    HybridTree::Tree32(tree) => {
                        t32_steps += 1;
                        let tv = Instant::now();
                        let v_out = eng.forward_tree32(&tree.tokens, &tree.depths, &tree.masks)?;
                        verify_ms += tv.elapsed().as_secs_f64() * 1e3;
                        let (p, a, b) = verify_ze_tree32(
                            &tree,
                            &v_out,
                            block_start,
                            &sp,
                            spec_mode == SpecMode::TreeMze,
                            gaad_step.as_ref(),
                        );
                        let rej = if burst_edit {
                            collect_rejected_branch(&tree.tokens, &tree.children, &p)
                        } else {
                            Default::default()
                        };
                        let mut p64 = smallvec::SmallVec::<[usize; 64]>::new();
                        p64.extend_from_slice(&p);
                        let mut a64 = smallvec::SmallVec::<[u32; 64]>::new();
                        a64.extend_from_slice(&a);
                        (p64, a64, b, true, rej)
                    }
                    HybridTree::Tree64(tree) => {
                        t32_steps += 1;
                        let tv = Instant::now();
                        let v_out = eng.forward_tree64(&tree.tokens, &tree.depths, &tree.masks)?;
                        verify_ms += tv.elapsed().as_secs_f64() * 1e3;
                        let (p, a, b) = verify_ze_tree64(
                            &tree,
                            &v_out,
                            block_start,
                            &sp,
                            spec_mode == SpecMode::TreeMze,
                            gaad_step.as_ref(),
                        );
                        let rej = if burst_edit {
                            collect_rejected_branch(&tree.tokens, &tree.children, &p)
                        } else {
                            Default::default()
                        };
                        (p, a, b, true, rej)
                    }
                };
                let tc = Instant::now();
                eng.commit_verified_tree_dflash(block_start, &acc_path)?;
                ctx_ms += tc.elapsed().as_secs_f64() * 1e3;
                let step_us = round.elapsed().as_micros() as f64;
                if used_suffix {
                    suffix_drafter.on_accept(acc_toks.len(), bonus_tok);
                } else {
                    if !used_chain2 {
                        cost_tracker.observe(used_tree32, step_us);
                    }
                    if let Some(policy) = &mut adaptive {
                        policy.observe_tree(acc_toks.len() + 1, step_us);
                    }
                }
                if used_chain2 && acc_toks.len() > DFLASH_NUM_SLOTS {
                    total_chain2_hit16 += 1;
                    total_chain2_extra += acc_toks.len() - DFLASH_NUM_SLOTS;
                }
                history.push(anchor);
                history.extend_from_slice(&acc_toks);
                if burst_edit && rej_seq.len() >= 3 {
                    suffix_drafter.observe_rejected(&history, &rej_seq);
                }
                if adaptive.is_none() {
                    gov.observe_draft(acc_toks.len() + 1);
                }
                n_steps += 1;

                for &tid in &acc_toks {
                    if n_gen >= max_tokens || emit_tok!(tid) {
                        stopped = true;
                        break;
                    }
                    n_gen += 1;
                }
                if !stopped && n_gen < max_tokens {
                    if emit_tok!(bonus_tok) {
                        stopped = true;
                    } else {
                        n_gen += 1;
                        anchor = bonus_tok;
                    }
                }
            }
        }
        let decode_s = td0.elapsed().as_secs_f64();

        // Grade JSON validity + exact facts
        let json_str = extract_json_str(&content_out);
        let parsed = serde_json::from_str::<serde_json::Value>(json_str);
        let json_ok = parsed.is_ok();
        let hay = match &parsed {
            Ok(v) => v.to_string().to_lowercase(),
            Err(_) => content_out.to_lowercase(),
        };
        let mut missing: Vec<&str> = Vec::new();
        for &f in &task.required_facts {
            if !hay.contains(&f.to_lowercase()) {
                missing.push(f);
            }
        }
        let pass = json_ok && missing.is_empty();
        if json_ok {
            json_valid_cnt += 1;
        }
        if pass {
            passed_cnt += 1;
        }

        let pf_tps = prompt_n as f64 / prefill_s.max(1e-6);
        let dc_tps = n_gen as f64 / decode_s.max(1e-6);
        let al = n_gen as f64 / n_steps.max(1) as f64;
        println!(
            "[{:02}/12 {:<2} {:<17}] {} | json={} | pp={:4} ({:6.0} t/s) | gen={:4} ({:5.1} t/s, AL={:.2}, suf={}/{}, w32={}, t32={}, c2={}) | d={:.2} v={:.2} c={:.2} ms{}",
            ti + 1,
            task.lang,
            task.id,
            if pass { "PASS" } else { "FAIL" },
            if json_ok { "OK " } else { "BAD" },
            prompt_n,
            pf_tps,
            n_gen,
            dc_tps,
            al,
            suf_steps,
            n_steps,
            w32_steps,
            t32_steps,
            c2_steps,
            draft_ms / n_steps.max(1) as f64,
            verify_ms / n_steps.max(1) as f64,
            ctx_ms / n_steps.max(1) as f64,
            if missing.is_empty() {
                String::new()
            } else {
                format!(" | missing={missing:?}")
            },
        );

        let e = lang_stats.entry(task.lang).or_insert((0, 0, 0, 0.0, 0));
        if pass {
            e.0 += 1;
        }
        e.1 += 1;
        e.2 += n_gen;
        e.3 += decode_s;
        e.4 += n_steps;

        total_prompt_toks += prompt_n;
        total_prefill_s += prefill_s;
        total_gen_toks += n_gen;
        total_decode_s += decode_s;
        total_steps += n_steps;
        total_suffix_steps += suf_steps;
        total_wide32_steps += w32_steps;
        total_tree32_steps += t32_steps;
        total_chain2_steps += c2_steps;
        total_draft_ms += draft_ms;
        total_verify_ms += verify_ms;
        total_ctx_ms += ctx_ms;
    }

    println!("--- Per-Language Summary ---");
    for (lang, (p, tot, gtok, ds, st)) in &lang_stats {
        println!(
            "  {lang}: {p}/{tot} PASS | gen={gtok} tok | {:.1} tok/s | AL={:.2}",
            *gtok as f64 / ds.max(1e-6),
            *gtok as f64 / (*st).max(1) as f64,
        );
    }
    println!(
        "{{\"eval\":\"multi_json\",\"passed\":{passed_cnt},\"json_valid\":{json_valid_cnt},\"total\":{},\"prompt_toks\":{total_prompt_toks},\"prefill_tps\":{:.1},\"gen_toks\":{total_gen_toks},\"decode_tps\":{:.1},\"avg_al\":{:.2},\"steps\":{total_steps},\"suffix_steps\":{total_suffix_steps},\"wide32_steps\":{total_wide32_steps},\"tree32_steps\":{total_tree32_steps},\"chain2_steps\":{total_chain2_steps},\"chain2_hit16\":{total_chain2_hit16},\"chain2_extra\":{total_chain2_extra},\"draft_ms\":{:.2},\"verify_ms\":{:.2},\"ctx_ms\":{:.2},\"wall_s\":{:.2}}}",
        tasks.len(),
        total_prompt_toks as f64 / total_prefill_s.max(1e-6),
        total_gen_toks as f64 / total_decode_s.max(1e-6),
        total_gen_toks as f64 / total_steps.max(1) as f64,
        total_draft_ms / total_steps.max(1) as f64,
        total_verify_ms / total_steps.max(1) as f64,
        total_ctx_ms / total_steps.max(1) as f64,
        total_prefill_s + total_decode_s,
    );
    Ok(())
}
