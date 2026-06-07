package main;
import com.alibaba.fastjson.JSONArray;
import com.alibaba.fastjson.JSON;
import com.alibaba.fastjson.JSONObject;

import org.apache.calcite.schema.SchemaPlus;
import org.apache.calcite.tools.Frameworks;
import org.apache.calcite.sql.type.SqlTypeName;

import java.io.*;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Collectors;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.nio.charset.StandardCharsets;
import main.trait.SimpleTable;

public class Utils {
    public static String readStringFromFile(String filePath) {
        String contentStr = "";
        try {
            File jsonFile = new File(filePath);
            FileReader fileReader = new FileReader(jsonFile);
            Reader reader = new InputStreamReader(new FileInputStream(jsonFile),"utf-8");
            int ch = 0;
            StringBuffer sb = new StringBuffer();
            while ((ch = reader.read()) != -1) {
                sb.append((char) ch);
            }
            fileReader.close();
            reader.close();
            contentStr = sb.toString();
            return contentStr;
        } catch (IOException e) {
            e.printStackTrace();
            return "[]";
        }
    }

    public static JSONArray readJsonFile(String filePath) {
        String contentStr = Utils.readStringFromFile(filePath);
        return JSON.parseArray(contentStr);
    }

    public static List<String> readSequenceFromFile(String filePath) {
        String contentStr = Utils.readStringFromFile(filePath);
        return Arrays.asList(contentStr.split("\n")).stream()
            .filter(line -> !line.trim().isEmpty())
            .collect(Collectors.toList());
    }

    public static SchemaPlus createSchema(JSONArray schemaJson) {
        SchemaPlus schema = Frameworks.createRootSchema(true);
        for (int i = 0; i < schemaJson.size(); i++) {
            JSONObject object = schemaJson.getJSONObject(i);
            SimpleTable.Builder temTable = SimpleTable.newBuilder(object.getString("table"));
            JSONArray columnsJsonArray = object.getJSONArray("columns");

            for (int j = 0; j < columnsJsonArray.size(); j++) {
                JSONObject subJson = columnsJsonArray.getJSONObject(j);
                String type = subJson.get("type").toString();

                // 规范类型为calcite类型
                if (SqlTypeName.get(type.toUpperCase()) == null) {
                    if (type.equalsIgnoreCase("character varying")) {
                        type = "varchar";
                    } else if (type.equalsIgnoreCase("character")) {
                        type = "char";
                    } else if (type.equalsIgnoreCase("numeric")) {
                        type = "decimal";
                    } else if (type.equalsIgnoreCase("string")) {
                        type = "varchar";
                    } else if (type.equalsIgnoreCase("int")) {
                        type = "integer";
                    } else if (type.toLowerCase().contains("decimal")) {
                        type = "decimal";
                    } else {
                            System.out.println("类型转换失败, 临时转成varchar, 字段为:" + subJson.get("name").toString() + ", 类型为:" + type);
                        type = "varchar";
                    }
                }
                SqlTypeName typeName = SqlTypeName.get(type.toUpperCase());
                temTable.addField((String) subJson.get("name"), typeName);
            }
            temTable.withRowCount(object.getInteger("rows"));
            schema.add(object.getString("table"), temTable.build());
        }
        return schema;
    }

    public static String md5(String input) {
        try {
            MessageDigest md = MessageDigest.getInstance("MD5");
            byte[] digest = md.digest(input.getBytes(StandardCharsets.UTF_8));
            StringBuilder sb = new StringBuilder();
            for (byte b : digest) {
                sb.append(String.format("%02x", b & 0xff));
            }
            return sb.toString();
        } catch (NoSuchAlgorithmException e) {
            e.printStackTrace();
            return "";
        }
    }
}